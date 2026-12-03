"""analyze(text): the one function the backend calls.

Runs every model that has been trained and reports which ones ran:
- mood (F3): valence/arousal per sentence, the entry average, and the first-to-last shift;
- emotions (F5): GoEmotions labels per sentence with probabilities. Per the plan these only
  help pick between nearby feeling words; they are never shown as a verdict on their own.
- topics (F8): Lemotif topics for the whole entry, each with its score and the window of
  sentences that scored highest (see topics.py).

A model that isn't trained is reported as null, never filled in.
"""
import os
from functools import lru_cache
from pathlib import Path

from .paths import CHECKPOINTS_DIR
from .segment import sentences

KINDS = ("mood", "emotions", "topics")


class ModelNotTrained(RuntimeError):
    pass


def model_dir(kind: str) -> Path | None:
    """WIO_MOOD_MODEL / WIO_EMOTIONS_MODEL, else the newest checkpoints/<kind>-*/ directory."""
    env = os.environ.get(f"WIO_{kind.upper()}_MODEL")
    if env:
        return Path(env)
    found = sorted(CHECKPOINTS_DIR.glob(f"{kind}-*/model.json"))
    if kind == "topics" and found:
        # Two kinds of topic model can coexist (TF-IDF and fine-tuned encoder): use the one that
        # did best on dev pseudo-entries, never a test score. Ties go to the newer one.
        import json
        def dev(p):
            try:
                return float(json.loads(p.read_text(encoding="utf-8")).get("dev_entry_macro_f1") or -1)
            except (OSError, ValueError):
                return -1.0
        return max(found, key=lambda p: (dev(p), p.stat().st_mtime)).parent
    return found[-1].parent if found else None


def default_model_dir() -> Path:
    found = model_dir("mood")
    if found is None:
        raise ModelNotTrained(
            f"No trained mood model in {CHECKPOINTS_DIR}. Train one with `python -m writeitout_ml.train`.")
    return found


@lru_cache(maxsize=2)
def _load_topics(path: str):
    from . import topics
    return topics.load(Path(path))


@lru_cache(maxsize=4)
def _load(path: str):
    from .model import EncoderModel
    return EncoderModel.load(Path(path))


def analyze(text: str, mood_dir: Path | None = None, emotions_dir: Path | None = None,
            topics_dir: Path | None = None) -> dict:
    dirs = {"mood": Path(mood_dir) if mood_dir else model_dir("mood"),
            "emotions": Path(emotions_dir) if emotions_dir else model_dir("emotions"),
            "topics": Path(topics_dir) if topics_dir else model_dir("topics")}
    if not any(dirs.values()):
        raise ModelNotTrained(
            f"No trained models in {CHECKPOINTS_DIR}. Train with `python -m writeitout_ml.train` "
            "and/or `python -m writeitout_ml.train_emotions`.")

    spans = sentences(text)
    rows = [{"start": s.start, "end": s.end} for s in spans]
    result = {"models": {k: (d.name if d else None) for k, d in dirs.items()}, "sentences": rows,
              "entry": None, "shift": None, "topics": None}
    if not spans:
        return result
    texts = [s.text for s in spans]

    if dirs["mood"]:
        from .model import predict
        model, tok, _ = _load(str(dirs["mood"]))
        for row, (v, a) in zip(rows, predict(model, tok, texts)):
            row["valence"], row["arousal"] = round(v, 3), round(a, 3)
        result["entry"] = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in ("valence", "arousal")}
        if len(rows) > 1:
            result["shift"] = {k: round(rows[-1][k] - rows[0][k], 3) for k in ("valence", "arousal")}

    if dirs["emotions"]:
        from .model import decide, predict_proba
        model, tok, _ = _load(str(dirs["emotions"]))
        for row, probs in zip(rows, predict_proba(model, tok, texts)):
            chosen = decide(probs, model.labels, model.thresholds)
            row["emotions"] = [{"label": l, "p": round(probs[model.labels.index(l)], 3)} for l in chosen]
    if dirs["topics"]:
        from .data import TOPICS
        from .topics import entry_scores
        tm = _load_topics(str(dirs["topics"]))
        wins, scores = entry_scores(tm, text)
        if wins:
            probs = tm.predict_proba([text[a:b] for a, b in wins])
            chosen = []
            for j, (t, sc, th) in enumerate(zip(TOPICS, scores, tm.thresholds)):
                if sc >= th:
                    best = max(range(len(wins)), key=lambda w: probs[w][j])
                    chosen.append({"topic": t, "score": round(sc, 3), "threshold": th,
                                   "start": wins[best][0], "end": wins[best][1]})
            result["topics"] = sorted(chosen, key=lambda c: -c["score"])
        else:
            result["topics"] = []
    return result
