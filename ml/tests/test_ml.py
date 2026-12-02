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
    text = "I woke up late. Then it rained!\nStill, the walk home helped."
    res = inference.analyze(text)
    assert res["model_version"] == "mood-2026-01-01" and len(res["sentences"]) == 3
    assert all(1 <= s["valence"] <= 5 for s in res["sentences"]) and res["shift"] is not None
    assert inference.analyze("")["sentences"] == []


def test_no_model_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "CHECKPOINTS_DIR", tmp_path)
    monkeypatch.delenv("WIO_MOOD_MODEL", raising=False)
    with pytest.raises(inference.ModelNotTrained):
        inference.analyze("Hello.")


@pytest.mark.skipif(not (paths.DATASETS_DIR / "emobank_writer.csv").exists(), reason="real datasets not present")
def test_real_data_shapes():
    assert [len(data.load_emobank(s)) for s in ("train", "dev", "test")] and len(data.load_eval_set()) == 388
