"""Tests run offline with a tiny randomly initialised BERT. They check the plumbing,
not model quality: a random model's predictions mean nothing."""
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
    with open(tmp_path / "emobank_writer.csv", "w", encoding="utf-8") as f:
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
    text = "I woke up late. Then it rained!\nStill, the walk home helped."
    res = inference.analyze(text)
    assert res["models"] == {"mood": "mood-2026-01-01", "emotions": None, "topics": None} and len(res["sentences"]) == 3
    assert "emotions" not in res["sentences"][0]  # untrained model reported as null, not filled in
    assert all(1 <= s["valence"] <= 5 for s in res["sentences"]) and res["shift"] is not None
    assert inference.analyze("")["sentences"] == []


def test_no_model_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "CHECKPOINTS_DIR", tmp_path)
    monkeypatch.delenv("WIO_MOOD_MODEL", raising=False)
    monkeypatch.delenv("WIO_EMOTIONS_MODEL", raising=False)
    monkeypatch.delenv("WIO_TOPICS_MODEL", raising=False)
    with pytest.raises(inference.ModelNotTrained):
        inference.analyze("Hello.")


@pytest.mark.skipif(not (paths.DATASETS_DIR / "emobank_writer.csv").exists(), reason="real datasets not present")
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
    for split in ("train", "dev", "test"):
        with open(csvs / f"goemotions_{split}.csv", "w", encoding="utf-8") as f:
            f.write("id,text,label_ids,labels\n")
            for i, s, t, ids in rows:
                if s == split or (split == "test" and s == "dev"):
                    names = ",".join(EMOTIONS[int(x)] for x in ids.split(","))
                    f.write(f'{i},{t},"{ids}","{names}"\n')
    return csvs


def test_goemotions_loader(goemo):
    tr = data.load_goemotions("train", root=goemo)
    assert tr[3] == LabeledText("d", "calm day", ("joy", "relief"))
    (goemo / "goemotions_dev.csv").write_text('id,text,label_ids,labels\nx,hi,17,sadness\n')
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
    res = inference.analyze("Happy day. Sad day.")
    assert res["models"] == {"mood": None, "emotions": "emotions-2026-01-01", "topics": None} and res["entry"] is None
    assert all(s["emotions"] and all(e["label"] in EMOTIONS for e in s["emotions"]) for s in res["sentences"])


@pytest.mark.skipif(not (paths.DATASETS_DIR / "goemotions_train.csv").exists(), reason="real datasets not present")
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
    with open(tmp_path / "lemotif.csv", "w", encoding="utf-8") as f:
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
    for k in ("MOOD", "EMOTIONS", "TOPICS"):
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
    assert inference.model_dir("topics").name == "topics-2026-01-01"


@pytest.mark.skipif(not (paths.DATASETS_DIR / "lemotif.csv").exists(), reason="real datasets not present")
def test_real_lemotif_split_sizes():
    assert [len(load_lemotif_topics(s)) for s in ("train", "dev", "test")] == [1043, 214, 214]
