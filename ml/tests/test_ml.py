"""Tests run offline with a tiny randomly initialised BERT. They check the plumbing,
not model quality: a random model's predictions mean nothing."""
import csv
import json
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertTokenizerFast

from writeitout_ml import data, evaluate, inference, paths, train
from writeitout_ml.model import MoodRegressor, predict
from writeitout_ml.segment import sentences


def test_sentences_keep_offsets():
    text = "I woke up late.  Then it rained!\nStill, the walk home helped.\n\nOkay"
    spans = sentences(text)
    assert [s.text for s in spans] == ["I woke up late.", "Then it rained!", "Still, the walk home helped.", "Okay"]
    for s in spans:
        assert text[s.start:s.end] == s.text
    assert sentences("   \n ") == []


@pytest.fixture
def tiny(tmp_path):
    words = "i woke up late then it rained still the walk home helped okay sad happy calm tired day".split()
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ",", "!", *words]))
    tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64)
    torch.manual_seed(0)
    return MoodRegressor.from_config(cfg, max_length=32), tok


def test_outputs_stay_on_scale(tiny):
    model, tok = tiny
    preds = predict(model, tok, ["i woke up late.", "happy day!", ""])
    assert len(preds) == 3 and all(1 <= v <= 5 and 1 <= a <= 5 for v, a in preds)


@pytest.fixture
def csvs(tmp_path):
    rows = [("a", "train", "happy day", 4.2, 3.4), ("b", "train", "sad day", 1.8, 2.6),
            ("c", "dev", "calm day", 3.6, 1.8), ("d", "dev", "tired day", 2.4, 2.0),
            ("e", "test", "okay", 3.0, 3.0), ("f", "train", "", 3.0, 3.0)]
    (tmp_path / "mood").mkdir()
    with open(tmp_path / "mood" / "emobank_writer.csv", "w", encoding="utf-8") as f:
        f.write("id,split,text,V,A,D,stdV,stdA,stdD,N\n")
        for i, s, t, v, a in rows:
            f.write(f'{i},{s},"{t}",{v},{a},3,0,0,0,5\n')
    (tmp_path / "eval_set").mkdir()
    (tmp_path / "eval_set" / "eval_labels.csv").write_text(
        "sentence_id,source,source_row,sentence_idx,text,valence,arousal,emotions,skip,notes\n"
        "E1,lemotif,1,0,happy day,4,3,joy,,\nE2,lemotif,2,0,???,,,,1,fragment\n", encoding="utf-8")
    return tmp_path


def test_loaders(csvs):
    tr = data.load_emobank("train", root=csvs)
    assert [e.id for e in tr] == ["a", "b"]  # empty text dropped
    assert data.load_eval_set(root=csvs) == [data.Example("E1", "happy day", 4.0, 3.0)]  # skip dropped
    with pytest.raises(ValueError):
        data.load_emobank("validation", root=csvs)


def test_metrics_and_mean_baseline(csvs):
    gold = data.load_emobank("dev", root=csvs)
    base = evaluate.MeanBaseline(data.load_emobank("train", root=csvs))
    assert (base.v, base.a) == pytest.approx((3.0, 3.0))
    m = evaluate.metrics(base.predict([e.text for e in gold]), gold)
    assert m["valence"]["pearson_r"] is None and m["valence"]["mae"] == 0.6
    perfect = evaluate.metrics([(e.valence, e.arousal) for e in gold], gold)
    assert perfect["arousal"]["mae"] == 0 and perfect["valence"]["pearson_r"] == 1.0


def test_train_save_load_analyze(tiny, csvs, tmp_path, monkeypatch):
    model, tok = tiny
    out = tmp_path / "checkpoints" / "mood-2026-01-01"
    report = train.train(model, tok, data.load_emobank("train", root=csvs), data.load_emobank("dev", root=csvs),
                         epochs=2, batch_size=2, lr=1e-3, out_dir=out)
    assert len(report["history"]) == 2 and (out / "training.json").exists()
    meta = json.loads((out / "model.json").read_text())
    assert meta["trained_on"] == "EmoBank writer train" and meta["selected_on"] == "EmoBank writer dev"

    monkeypatch.setattr(inference, "CHECKPOINTS_DIR", out.parent)
    monkeypatch.delenv("WIO_MOOD_MODEL", raising=False)
    monkeypatch.delenv("WIO_EMOTIONS_MODEL", raising=False)
    monkeypatch.delenv("WIO_TOPICS_MODEL", raising=False)
    monkeypatch.delenv("WIO_NEEDS_MODEL", raising=False)
    text = "I woke up late. Then it rained!\nStill, the walk home helped."
    res = inference.analyze(text)
    assert res["models"] == {"mood": "mood-2026-01-01", "emotions": None, "topics": None, "patterns": None,
                             "needs": None} and len(res["sentences"]) == 3
    assert "emotions" not in res["sentences"][0]  # untrained model reported as null, not filled in
    assert all(1 <= s["valence"] <= 5 for s in res["sentences"]) and res["shift"] is not None
    assert inference.analyze("")["sentences"] == []


def test_no_model_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "CHECKPOINTS_DIR", tmp_path)
    monkeypatch.delenv("WIO_MOOD_MODEL", raising=False)
    monkeypatch.delenv("WIO_EMOTIONS_MODEL", raising=False)
    monkeypatch.delenv("WIO_TOPICS_MODEL", raising=False)
    monkeypatch.delenv("WIO_NEEDS_MODEL", raising=False)
    with pytest.raises(inference.ModelNotTrained):
        inference.analyze("Hello.")


@pytest.mark.skipif(not (paths.DATASETS_DIR / "mood" / "emobank_writer.csv").exists(), reason="real datasets not present")
def test_real_data_shapes():
    assert [len(data.load_emobank(s)) for s in ("train", "dev", "test")] and len(data.load_eval_set()) == 388


# ---------- F5 ----------

from writeitout_ml import emotions_eval, train_emotions
from writeitout_ml.data import EMOTIONS, LabeledText
from writeitout_ml.model import EmotionClassifier, EncoderModel, decide, predict_proba


@pytest.fixture
def goemo(csvs):
    rows = [("a", "train", "happy day", "17"), ("b", "train", "sad day", "25"), ("c", "train", "okay", "27"),
            ("d", "train", "calm day", "17,23"), ("e", "dev", "happy day", "17"), ("f", "dev", "tired day", "25")]
    (csvs / "emotions").mkdir()
    for split in ("train", "dev", "test"):
        with open(csvs / "emotions" / f"goemotions_{split}.csv", "w", encoding="utf-8") as f:
            f.write("id,text,label_ids,labels\n")
            for i, s, t, ids in rows:
                if s == split or (split == "test" and s == "dev"):
                    names = ",".join(EMOTIONS[int(x)] for x in ids.split(","))
                    f.write(f'{i},{t},"{ids}","{names}"\n')
    return csvs


def test_goemotions_loader(goemo):
    tr = data.load_goemotions("train", root=goemo)
    assert tr[3] == LabeledText("d", "calm day", ("joy", "relief"))
    (goemo / "emotions" / "goemotions_dev.csv").write_text('id,text,label_ids,labels\nx,hi,17,sadness\n')
    with pytest.raises(ValueError, match="disagree"):
        data.load_goemotions("dev", root=goemo)


def test_eval_set_emotions(csvs):
    assert data.load_eval_set_emotions(root=csvs) == [LabeledText("E1", "happy day", ("joy",))]


def test_emotion_metrics_and_thresholds():
    gold = [LabeledText("1", "", ("joy",)), LabeledText("2", "", ("sadness",)), LabeledText("3", "", ("joy", "relief"))]
    perfect = emotions_eval.metrics([list(g.labels) for g in gold], gold)
    assert perfect["macro_f1"] == 1.0 and perfect["exact_match"] == 1.0 and perfect["macro_over"].startswith("3 ")
    neutral = emotions_eval.metrics([["neutral"]] * 3, gold)
    assert neutral["macro_f1"] == 0.0 and neutral["micro_f1"] == 0.0
    j = EMOTIONS.index("joy")
    probs = [[0.0] * len(EMOTIONS) for _ in gold]
    probs[0][j], probs[1][j], probs[2][j] = 0.4, 0.3, 0.35
    assert emotions_eval.tune_thresholds(probs, gold)[j] == 0.35  # separates 0.4/0.35 (joy) from 0.3


def test_decide_never_empty():
    probs = [0.1] * len(EMOTIONS)
    probs[EMOTIONS.index("fear")] = 0.2
    assert decide(probs, list(EMOTIONS), [0.5] * len(EMOTIONS)) == ["fear"]
    probs[EMOTIONS.index("joy")] = 0.9
    assert decide(probs, list(EMOTIONS), [0.5] * len(EMOTIONS)) == ["joy"]


def test_emotions_train_save_load_analyze(tiny, goemo, tmp_path, monkeypatch):
    _, tok = tiny
    cfg = tiny[0].encoder.config
    model = EmotionClassifier.from_config(cfg, max_length=32)
    out = tmp_path / "checkpoints" / "emotions-2026-01-01"
    report = train_emotions.train(model, tok, data.load_goemotions("train", root=goemo),
                                  data.load_goemotions("dev", root=goemo), epochs=2, batch_size=2, lr=1e-3, out_dir=out)
    assert len(report["history"]) == 2
    loaded, ltok, meta = EncoderModel.load(out)
    assert isinstance(loaded, EmotionClassifier) and meta["labels"] == list(EMOTIONS)
    assert loaded.thresholds == meta["thresholds"] and len(loaded.thresholds) == 28
    p = predict_proba(loaded, ltok, ["happy day"])[0]
    assert len(p) == 28 and all(0 <= x <= 1 for x in p)

    monkeypatch.setattr(inference, "CHECKPOINTS_DIR", out.parent)
    monkeypatch.delenv("WIO_MOOD_MODEL", raising=False)
    monkeypatch.delenv("WIO_EMOTIONS_MODEL", raising=False)
    monkeypatch.delenv("WIO_TOPICS_MODEL", raising=False)
    monkeypatch.delenv("WIO_NEEDS_MODEL", raising=False)
    res = inference.analyze("Happy day. Sad day.")
    assert res["models"] == {"mood": None, "emotions": "emotions-2026-01-01", "topics": None, "patterns": None,
                             "needs": None} and res["entry"] is None
    assert all(s["emotions"] and all(e["label"] in EMOTIONS for e in s["emotions"]) for s in res["sentences"])


@pytest.mark.skipif(not (paths.DATASETS_DIR / "emotions" / "goemotions_train.csv").exists(), reason="real datasets not present")
def test_real_goemotions_and_eval_labels():
    assert [len(data.load_goemotions(s)) for s in ("train", "dev", "test")] == [43410, 5426, 5427]
    assert len(data.load_eval_set_emotions()) == 388


# ---------- F8 topics ----------

from writeitout_ml import topics, train_topics
from writeitout_ml.data import TOPICS, load_lemotif_topics
from writeitout_ml.model import TopicClassifier, predict_softmax


@pytest.fixture
def lemotif(tmp_path):
    cols = ["Answer"] + [f"Answer.t1.{t}.raw" for t in TOPICS]
    rows = []
    samples = {"sleep": "i woke up late. tired day.", "exercise": "the walk home helped. calm day.",
               "work": "okay day. still the walk.", "family": "happy day. i woke up."}
    for i in range(60):
        t = list(samples)[i % 4]
        rows.append([f"{samples[t]} {i}"] + ["TRUE" if x == t else "FALSE" for x in TOPICS])
    rows.append(["no topic here"] + ["FALSE"] * len(TOPICS))
    (tmp_path / "topics").mkdir()
    with open(tmp_path / "topics" / "lemotif.csv", "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(r) + "\n")
    return tmp_path


def test_lemotif_split_is_stable_and_complete(lemotif):
    parts = [load_lemotif_topics(s, root=lemotif) for s in ("train", "dev", "test")]
    assert sum(map(len, parts)) == 60  # the row without a topic is dropped
    assert len({e.id for p in parts for e in p}) == 60
    assert data.lemotif_split("same text") == data.lemotif_split("  same text ")


def test_set_metrics_and_pseudo_entries():
    m = topics.set_metrics([{"work"}, {"sleep", "food"}], [{"work"}, {"sleep"}])
    assert m["per_topic"]["work"]["f1"] == 1.0 and m["per_topic"]["food"]["precision"] == 0.0
    rows = [data.LabeledText(str(i), f"Text {i}.", (TOPICS[i % 3],)) for i in range(7)]
    pe = topics.pseudo_entries(rows)
    assert len(pe) == 2 and pe[0][1] == {TOPICS[0], TOPICS[1], TOPICS[2]}


def test_windows_cover_the_text():
    text = "One. Two. Three. Four."
    assert topics.windows(text) == [(0, 9), (5, 16), (10, 22)]
    assert topics.windows("Only one.") == [(0, 9)] and topics.windows("  ") == []


def test_tfidf_train_save_load(lemotif, tmp_path, monkeypatch):
    monkeypatch.setattr(topics, "load_lemotif_topics", lambda s: load_lemotif_topics(s, root=lemotif))
    m = topics.TfidfTopics.fit(load_lemotif_topics("train", root=lemotif), load_lemotif_topics("dev", root=lemotif))
    m.thresholds, dev_f1 = topics.tune_on_dev(m)
    out = tmp_path / "checkpoints" / "topics-tfidf-2026-01-01"
    m.save(out, extra={"dev_entry_macro_f1": dev_f1})
    loaded = topics.load(out)
    p = loaded.predict_proba(["i woke up late. tired day."])[0]
    assert len(p) == len(TOPICS) and abs(sum(p) - 1) < 1e-6 and TOPICS[p.index(max(p))] == "sleep"
    assert len(loaded.thresholds) == len(TOPICS)


def test_topics_encoder_train_and_analyze(tiny, lemotif, tmp_path, monkeypatch):
    monkeypatch.setattr(topics, "load_lemotif_topics", lambda s: load_lemotif_topics(s, root=lemotif))
    _, tok = tiny
    model = TopicClassifier.from_config(tiny[0].encoder.config, max_length=32)
    out = tmp_path / "checkpoints" / "topics-2026-01-01"
    report = train_topics.train(model, tok, load_lemotif_topics("train", root=lemotif),
                                load_lemotif_topics("dev", root=lemotif), epochs=1, batch_size=8, lr=1e-3, out_dir=out)
    assert len(report["entry_thresholds"]) == len(TOPICS)
    loaded, ltok, meta = EncoderModel.load(out)
    assert isinstance(loaded, TopicClassifier) and meta["labels"] == list(TOPICS) and "dev_entry_macro_f1" in meta
    p = predict_softmax(loaded, ltok, ["happy day"])[0]
    assert len(p) == len(TOPICS) and abs(sum(p) - 1) < 1e-4

    monkeypatch.setattr(inference, "CHECKPOINTS_DIR", out.parent)
    for k in ("MOOD", "EMOTIONS", "TOPICS", "PATTERNS", "NEEDS"):
        monkeypatch.delenv(f"WIO_{k}_MODEL", raising=False)
    inference._load_topics.cache_clear()
    res = inference.analyze("I woke up late. Tired day. The walk home helped.")
    assert res["models"]["topics"] == "topics-2026-01-01" and isinstance(res["topics"], list)
    for t in res["topics"]:
        assert t["topic"] in TOPICS and t["score"] >= t["threshold"] and 0 <= t["start"] < t["end"]


def test_topic_model_choice_uses_dev_score(tmp_path, monkeypatch):
    for name, f1 in (("topics-2026-01-01", 0.7), ("topics-tfidf-2026-01-02", 0.6)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.json").write_text(json.dumps({"kind": "topics", "dev_entry_macro_f1": f1}))
    monkeypatch.setattr(inference, "CHECKPOINTS_DIR", tmp_path)
    monkeypatch.delenv("WIO_TOPICS_MODEL", raising=False)
    monkeypatch.delenv("WIO_NEEDS_MODEL", raising=False)
    assert inference.model_dir("topics").name == "topics-2026-01-01"


@pytest.mark.skipif(not (paths.DATASETS_DIR / "topics" / "lemotif.csv").exists(), reason="real datasets not present")
def test_real_lemotif_split_sizes():
    assert [len(load_lemotif_topics(s)) for s in ("train", "dev", "test")] == [1043, 214, 214]


# ---------- F6 thinking patterns ----------

from writeitout_ml import patterns as pat  # noqa: E402
from writeitout_ml import train_patterns  # noqa: E402
from writeitout_ml.model import PatternClassifier  # noqa: E402


@pytest.fixture
def pattern_data(tmp_path):
    rows = []
    for i in range(60):
        q = f"I woke up late. It rained all day. I always ruin everything {i}. The walk home helped."
        rows.append({"Id_Number": str(i), "Patient Question": q,
                     "Distorted part": f"I always ruin everything {i}." if i % 2 else "",
                     "Dominant Distortion": "Overgeneralization" if i % 2 else "No Distortion",
                     "Secondary Distortion (Optional)": "Labeling" if i % 4 == 1 else ""})
    (tmp_path / "patterns").mkdir()
    with open(tmp_path / "patterns" / "Annotated_data.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(tmp_path / "patterns" / "thinking_traps.csv", "w", encoding="utf-8", newline="") as f:
        f.write("thought,thinking_trap\nI always fail,Overgeneralizing\nI always fail,Labeling\n"
                "They hate me,Mind reading\nI feel sad,Negative feeling or emotion\nNice day,Not distorted\n"
                "Mixed one,Labeling\nMixed one,Not distorted\n")
    with open(tmp_path / "patterns" / "cognitive_reframing.csv", "w", encoding="utf-8", newline="") as f:
        f.write('situation,thought,reframe,thinking_traps_addressed\ns,It is all my fault,r,"personalizing,blaming"\n'
                "s,I'm worse than everyone,r,comparing and despairing\n")
    return tmp_path


def test_pattern_loaders_and_mapping(pattern_data):
    units = [u for s in ("train", "dev", "test") for u in pat.load_tqa(s, root=pattern_data)]
    assert len({u.group for u in units}) == 60          # every question lands in exactly one split
    marked = [u for u in units if u.labels]
    assert marked and all(u.text.startswith("I always ruin") for u in marked)
    assert any(u.labels == {"overgeneralization", "labeling"} for u in marked)
    assert all(not u.labels for u in units if not u.text.startswith("I always ruin"))
    # Split by question: no question id appears in two splits.
    seen = {}
    for s in ("train", "dev", "test"):
        for u in pat.load_tqa(s, root=pattern_data):
            assert seen.setdefault(u.group, s) == s

    tt = {u.text: u.labels for u in pat.load_thinking_trap(root=pattern_data)}
    assert tt["I always fail"] == {"overgeneralization", "labeling"}
    assert tt["They hate me"] == {"mind_reading"}
    assert tt["Nice day"] == set()
    assert tt["It is all my fault"] == {"personalization"}
    assert "I feel sad" not in tt and "I'm worse than everyone" not in tt   # no counterpart label
    assert "Mixed one" not in tt                                             # distorted and not


def test_precision_thresholds_switch_off_unreachable_patterns():
    units = [pat.Unit(str(i), str(i), "x", {"labeling"} if i < 10 else set()) for i in range(40)]
    good = [[0.0] * 4 + [0.9 if i < 10 else 0.1] + [0.0] * 5 for i in range(40)]
    th = pat.precision_thresholds(good, units)
    assert th[4] is not None and all(t is None for j, t in enumerate(th) if j != 4)
    m = pat.metrics(good, units, th)
    assert m["per_pattern"]["labeling"]["precision"] == 1.0 and m["detection"]["kappa"] == 1.0
    noisy = [[0.5] * 10 for _ in range(40)]
    assert pat.precision_thresholds(noisy, units)[4] is None


def test_kappa():
    assert pat.kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert abs(pat.kappa([True, True, False, False], [True, False, True, False])) < 1e-9


def test_patterns_tfidf_and_encoder_end_to_end(tiny, pattern_data, tmp_path, monkeypatch):
    monkeypatch.setattr(pat, "DATASETS_DIR", pattern_data)
    train, dev = pat.load_tqa("train", root=pattern_data), pat.load_tqa("dev", root=pattern_data)
    m = pat.TfidfPatterns.fit(train, dev)
    m.thresholds = pat.precision_thresholds(m.predict_proba([u.text for u in dev]), dev, min_hits=1)
    out = tmp_path / "checkpoints" / "patterns-tfidf-2026-01-01"
    m.save(out)
    loaded = pat.load(out)
    assert len(loaded.predict_proba(["I always ruin everything."])[0]) == len(pat.LABELS)

    _, tok = tiny
    enc = PatternClassifier.from_config(tiny[0].encoder.config, max_length=32)
    eout = tmp_path / "checkpoints" / "patterns-2026-01-02"
    report = train_patterns.train(enc, tok, train, dev, epochs=1, batch_size=8, lr=1e-3, out_dir=eout)
    assert report["best_epoch"] == 1
    model, _, meta = EncoderModel.load(eout)
    assert isinstance(model, PatternClassifier) and len(meta["thresholds"]) == len(pat.LABELS)

    monkeypatch.setattr(inference, "CHECKPOINTS_DIR", out.parent)
    for k in ("MOOD", "EMOTIONS", "TOPICS", "PATTERNS", "NEEDS"):
        monkeypatch.delenv(f"WIO_{k}_MODEL", raising=False)
    inference._load_patterns.cache_clear()
    res = inference.analyze("I woke up late. I always ruin everything. The walk home helped.")
    assert res["models"]["patterns"] in ("patterns-tfidf-2026-01-01", "patterns-2026-01-02")
    for p in res["patterns"]:
        assert p["pattern"] in pat.LABELS and p["p"] >= p["threshold"] and p["start"] < p["end"]


# ---------- F10 needs ----------

def _tiny_nli(tmp_path, id2label):
    from transformers import BertForSequenceClassification
    words = "i had to stay late again my boss decides everything feel forced free".split()
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ",", "'", *words]))
    tok = BertTokenizerFast(vocab_file=str(vocab), do_lower_case=True)
    cfg = BertConfig(vocab_size=tok.vocab_size, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=160, num_labels=3,
                     id2label=id2label, label2id={v: k for k, v in id2label.items()})
    torch.manual_seed(0)
    return BertForSequenceClassification(cfg), tok


@pytest.mark.parametrize("id2label", [{0: "contradiction", 1: "entailment", 2: "neutral"},
                                      {0: "entailment", 1: "neutral", 2: "contradiction"}])
def test_needs_scores_follow_the_models_label_order(tmp_path, id2label):
    from writeitout_ml import needs
    model, tok = _tiny_nli(tmp_path, id2label)
    nli = needs.NliNeeds(model, tok, {})
    assert model.config.id2label[nli.entail] == "entailment" and model.config.id2label[nli.contra] == "contradiction"
    pairs = [("i had to stay late", h) for h in needs.ITEMS["autonomy_frustrated"]]
    probs = nli.entailment(pairs)
    with torch.no_grad():
        enc = tok([p for p, _ in pairs], [h for _, h in pairs], truncation="only_first", max_length=128,
                  padding=True, return_tensors="pt")
        logits = model(**enc).logits
    two_way = torch.softmax(logits[:, [nli.contra, nli.entail]], dim=-1)[:, 1].tolist()
    assert probs == pytest.approx(two_way, abs=1e-5)
    rows = nli.sentence_scores(["i had to stay late.", "my boss decides everything."])
    assert len(rows) == 2 and set(rows[0]) == set(needs.LABELS)
    # a label's sentence score is the max over its four items
    assert rows[0]["autonomy_frustrated"] == pytest.approx(max(probs), abs=1e-5)


def test_entry_needs_picks_the_best_sentence():
    from writeitout_ml import needs
    scores = [{lab: 0.1 for lab in needs.LABELS}, {lab: 0.2 for lab in needs.LABELS}]
    scores[0]["autonomy_frustrated"] = 0.95
    out = needs.entry_needs(scores, [(0, 10), (11, 30)])
    assert out["autonomy_frustrated"] == {"score": 0.95, "start": 0, "end": 10}
    assert out["competence_satisfied"] == {"score": 0.2, "start": 11, "end": 30}
    assert needs.entry_needs([], []) == {}
    assert all(len(v) == 4 for v in needs.ITEMS.values()) and len(needs.ITEMS) == 6


def test_needs_in_analyze(tmp_path, monkeypatch):
    from writeitout_ml import needs
    model, tok = _tiny_nli(tmp_path, {0: "entailment", 1: "neutral", 2: "contradiction"})
    out = tmp_path / "checkpoints" / "needs-nli"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "model.json").write_text(json.dumps({"kind": "needs", "default_threshold": 0.9}))
    monkeypatch.setattr(inference, "CHECKPOINTS_DIR", out.parent)
    for k in ("MOOD", "EMOTIONS", "TOPICS", "PATTERNS", "NEEDS"):
        monkeypatch.delenv(f"WIO_{k}_MODEL", raising=False)
    inference._load_needs.cache_clear()
    text = "I had to stay late again. My boss decides everything."
    res = inference.analyze(text)
    assert res["models"]["needs"] == "needs-nli" and res["entry"] is None
    labs = res["needs"]["labels"]
    assert set(labs) == set(needs.LABELS) and res["needs"]["default_threshold"] == 0.9
    for v in labs.values():
        assert 0 <= v["score"] <= 1 and text[v["start"]:v["end"]] in ("I had to stay late again.", "My boss decides everything.")


def test_split_before_I_after_ordinary_words():
    t = "My boss decides everything for me. I called my sister. It is ok. I guess.\nDr. I went. See e.g. I think so."
    got = [s.text for s in sentences(t)]
    assert got == ["My boss decides everything for me.", "I called my sister.", "It is ok.", "I guess.",
                   "Dr. I went.", "See e.g. I think so."]
    for s in sentences(t):
        assert t[s.start:s.end] == s.text
    assert [s.text for s in sentences("Told me. I cried.", journal=False)] == ["Told me. I cried."]


def test_needs_three_way_counts_neutral(tmp_path):
    from writeitout_ml import needs
    model, tok = _tiny_nli(tmp_path, {0: "contradiction", 1: "entailment", 2: "neutral"})
    nli = needs.NliNeeds(model, tok, {"entailment": "three_way"})
    pairs = [("i had to stay late", h) for h in needs.ITEMS["autonomy_frustrated"]]
    both = nli.entailment_both(pairs)
    with torch.no_grad():
        enc = tok([p for p, _ in pairs], [h for _, h in pairs], truncation="only_first", max_length=128,
                  padding=True, return_tensors="pt")
        full = torch.softmax(model(**enc).logits, dim=-1)[:, 1].tolist()
    assert both["three_way"] == pytest.approx(full, abs=1e-5)
    assert nli.entailment(pairs) == pytest.approx(full, abs=1e-5)  # mode from meta
    assert all(t <= w + 1e-6 for t, w in zip(both["three_way"], both["two_way"]))  # neutral only takes away
    with pytest.raises(ValueError):
        needs.NliNeeds(model, tok, {"entailment": "bogus"})


def test_negation_pairs_file_is_valid():
    from writeitout_ml.data import EMOTIONS
    from writeitout_ml.needs import LABELS
    from writeitout_ml.negation import load_pairs
    pairs = load_pairs()
    assert len({p["id"] for p in pairs}) == len(pairs)
    for p in pairs:
        assert p["affirmed"] != p["negated"]
        assert p["mood"] or p["emotion"] or p["need"], p["id"]
        assert not p["emotion"] or p["emotion"] in EMOTIONS, p["id"]
        assert not p["need"] or p["need"] in LABELS, p["id"]


def test_negation_mood_direction_and_landing():
    from writeitout_ml.negation import score_mood
    pairs = [{"id": "a", "category": "not", "affirmed": "happy", "negated": "not happy", "mood": "pos"},
             {"id": "b", "category": "not", "affirmed": "sad", "negated": "not sad", "mood": "neg"},
             {"id": "c", "category": "never", "affirmed": "calm", "negated": "never calm", "mood": "pos"}]
    vals = {"happy": 4.0, "not happy": 2.5, "sad": 1.5, "not sad": 3.0, "calm": 3.5, "never calm": 3.6}
    s = score_mood(pairs, lambda ts: [vals[t] for t in ts])
    assert (s["n"], s["right_way"]) == (3, 2)
    assert [w["id"] for w in s["wrong"]] == ["c"]
    assert s["by_category"]["not"]["right_way"] == 2
    assert s["negated_reads"]["neg"] == {"pleasant": 0, "about neutral": 1, "unpleasant": 0}
    assert s["negated_reads"]["pos"]["unpleasant"] == 1 and s["negated_reads"]["pos"]["pleasant"] == 1


def test_negation_needs_threshold_counts():
    from writeitout_ml.negation import score_needs
    pairs = [{"id": "x", "category": "not", "affirmed": "A", "negated": "nA", "need": "autonomy_satisfied"},
             {"id": "y", "category": "not", "affirmed": "B", "negated": "nB", "need": "relatedness_frustrated"}]
    base = {"autonomy_satisfied": 0.0, "autonomy_frustrated": 0.0,
            "relatedness_satisfied": 0.0, "relatedness_frustrated": 0.0}
    sc = {"A": {**base, "autonomy_satisfied": 0.95}, "nA": {**base, "autonomy_satisfied": 0.2, "autonomy_frustrated": 0.97},
          "B": {**base, "relatedness_frustrated": 0.5}, "nB": {**base, "relatedness_frustrated": 0.6}}
    s = score_needs(pairs, lambda ts: [sc[t] for t in ts], 0.9)
    assert s["right_way"] == 1 and s["wrong"][0]["id"] == "y"
    assert (s["reached_when_affirmed"], s["below_when_negated"]) == (1, 1)
    assert s["rows"][0]["opposite"] == "autonomy_frustrated" and s["rows"][0]["opposite_negated"] == 0.97


def test_negation_emotions_dropped():
    from writeitout_ml.negation import score_emotions
    pairs = [{"id": "e", "category": "not", "affirmed": "angry", "negated": "not angry", "emotion": "anger"}]
    labels, th = ["anger", "joy"], [0.5, 0.5]
    probs = {"angry": [0.9, 0.0], "not angry": [0.3, 0.0]}
    s = score_emotions(pairs, lambda ts: [probs[t] for t in ts], labels, th)
    assert (s["right_way"], s["chosen_when_affirmed"], s["dropped"]) == (1, 1, 1)


def test_needs_sorting_keeps_input_order(tmp_path):
    from writeitout_ml import needs
    model, tok = _tiny_nli(tmp_path, {0: "entailment", 1: "neutral", 2: "contradiction"})
    texts = ["i had to stay late again.", "free.", "my boss decides everything i feel forced.", "late."]
    plain = needs.NliNeeds(model, tok, {}).sentence_scores(texts)
    srt = needs.NliNeeds(model, tok, {"sort_by_length": True}).sentence_scores(texts)
    for a, b in zip(plain, srt):
        assert a == pytest.approx(b, abs=1e-4)


def test_needs_load_uses_the_saved_dtype(tmp_path):
    import json
    from writeitout_ml import needs
    model, tok = _tiny_nli(tmp_path / "m" if (tmp_path / "m").mkdir() is None else tmp_path,
                           {0: "entailment", 1: "neutral", 2: "contradiction"})
    out = tmp_path / "nli"
    model.half().save_pretrained(out)
    tok.save_pretrained(out)
    (out / "model.json").write_text(json.dumps({"compute_dtype": "float32"}), encoding="utf-8")
    nli = needs.NliNeeds.load(out)
    assert next(nli.model.parameters()).dtype == torch.float32
    (out / "model.json").write_text(json.dumps({}), encoding="utf-8")
    assert next(needs.NliNeeds.load(out).model.parameters()).dtype == torch.float16
    assert len(nli.sentence_scores(["i had to stay late."])) == 1


def test_negation_aug_file_is_clean():
    import csv, re
    from writeitout_ml.train_negation import AUG_PATH, RULES, load_aug
    rows = list(csv.DictReader(open(AUG_PATH, encoding="utf-8")))
    assert {r["rule"] for r in rows} == set(RULES)
    assert len({r["text"].lower() for r in rows}) == len(rows)
    assert len({r["id"] for r in rows}) == len(rows)
    test = set()
    with open(AUG_PATH.parents[1] / "eval_set" / "negation_pairs.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            test |= {r["affirmed"].strip().lower(), r["negated"].strip().lower()}
    assert not test & {r["text"].strip().lower() for r in rows}, "augmentation must not copy a test sentence"
    neg = re.compile(r"\b(not|no|never|nothing|nobody|stopped|won't|can't|couldn't)\b|n't", re.I)
    assert all(neg.search(r["text"]) for r in rows)
    train, dev = load_aug()
    assert len(train) + len(dev) == len(rows)
    assert {r["rule"] for r in dev} == set(RULES)
    assert not {r["id"] for r in train} & {r["id"] for r in dev}


def test_gated_mood_uses_negation_model_only_for_negated_valence(monkeypatch, tmp_path):
    from writeitout_ml import inference, model as model_mod
    gated_dir, base_dir = tmp_path / "mood-neg", tmp_path / "mood-base"
    loaded = {str(gated_dir): ("neg", None, {"gate": "negation", "base": "mood-base"}),
              str(base_dir): ("base", None, {})}
    monkeypatch.setattr(inference, "_load", lambda p: loaded[p])
    monkeypatch.setattr(model_mod, "predict",
                        lambda m, tok, ts: [((9.0, 8.0) if m == "neg" else (3.0, 2.0)) for _ in ts])
    out = inference.mood_predict(gated_dir, ["I'm calm.", "I'm not stressed anymore."])
    assert out == [(3.0, 2.0), (9.0, 2.0)]
    assert inference.mood_predict(base_dir, ["I'm not ok."]) == [(3.0, 2.0)]
