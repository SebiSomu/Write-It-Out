"""analyze(text): the one function the backend calls.

Runs every model that has been trained and reports which ones ran:
- mood (F3): valence/arousal per sentence, the entry average, and the first-to-last shift;
- emotions (F5): GoEmotions labels per sentence with probabilities. Per the plan these only
  help pick between nearby feeling words; they are never shown as a verdict on their own.
- topics (F8): Lemotif topics for the whole entry, each with its score and the window of
  sentences that scored highest (see topics.py).
- patterns (F6, experimental): thinking patterns per sentence, only those above their
  high-precision threshold (see patterns.py). Patterns with no threshold are never reported.
- needs (F10, experimental): a zero-shot NLI score per Self-Determination Theory need for the
  whole entry, with the best sentence as evidence (see needs.py). All six scores are returned;
  the backend decides which to show, because the threshold adapts to the writer's answers.

A model that isn't trained is reported as null, never filled in.
"""
import os
from functools import lru_cache
from pathlib import Path

from .paths import CHECKPOINTS_DIR
from .segment import sentences

KINDS = ("mood", "emotions", "topics", "patterns", "needs")


class ModelNotTrained(RuntimeError):
    pass


def model_dir(kind: str) -> Path | None:
    """WIO_MOOD_MODEL / WIO_EMOTIONS_MODEL, else the newest checkpoints/<kind>-*/ directory."""
    env = os.environ.get(f"WIO_{kind.upper()}_MODEL")
    if env:
        return Path(env)
    found = sorted(CHECKPOINTS_DIR.glob(f"{kind}-*/model.json"))
    if kind in ("topics", "patterns") and found:
        # Two kinds of model can coexist (TF-IDF and fine-tuned encoder): use the one that did best
        # on dev (topics: dev pseudo-entry macro-F1; patterns: dev macro AP), never a test score.
        import json
        def dev(p):
            try:
                meta = json.loads(p.read_text(encoding="utf-8"))
                return float(meta.get("dev_entry_macro_f1") or meta.get("dev_macro_ap") or -1)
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


@lru_cache(maxsize=2)
def _load_patterns(path: str):
    from . import patterns
    return patterns.load(Path(path))


@lru_cache(maxsize=1)
def _load_needs(path: str):
    from .needs import NliNeeds
    return NliNeeds.load(Path(path))


@lru_cache(maxsize=4)
def _load(path: str):
    from .model import EncoderModel
    return EncoderModel.load(Path(path))


def mood_predict(mood_dir: Path, texts: list[str]) -> list[tuple[float, float]]:
    """Valence and arousal per text. A gated checkpoint ("gate": "negation", see train_negation.py)
    keeps its base model for everything except the valence of sentences with a negation cue."""
    from .model import predict
    model, tok, meta = _load(str(mood_dir))
    if meta.get("gate") != "negation":
        return predict(model, tok, texts)
    from .negcue import has_negation
    base, base_tok, _ = _load(str(Path(mood_dir).parent / meta["base"]))
    out = predict(base, base_tok, texts)
    idx = [i for i, t in enumerate(texts) if has_negation(t)]
    if idx:
        for i, (v, _a) in zip(idx, predict(model, tok, [texts[i] for i in idx])):
            out[i] = (v, out[i][1])
    return out


def analyze(text: str, mood_dir: Path | None = None, emotions_dir: Path | None = None,
            topics_dir: Path | None = None, patterns_dir: Path | None = None,
            needs_dir: Path | None = None, only: tuple[str, ...] | None = None) -> dict:
    """only: run just these kinds (the backend caches each kind separately); the others are
    reported as not run (null), exactly like an untrained model."""
    dirs = {"mood": Path(mood_dir) if mood_dir else model_dir("mood"),
            "emotions": Path(emotions_dir) if emotions_dir else model_dir("emotions"),
            "topics": Path(topics_dir) if topics_dir else model_dir("topics"),
            "patterns": Path(patterns_dir) if patterns_dir else model_dir("patterns"),
            "needs": Path(needs_dir) if needs_dir else model_dir("needs")}
    if only is not None:
        dirs = {k: (d if k in only else None) for k, d in dirs.items()}
    if not any(dirs.values()):
        raise ModelNotTrained(
            f"No trained models in {CHECKPOINTS_DIR}. Train with `python -m writeitout_ml.train` "
            "and/or `python -m writeitout_ml.train_emotions`.")

    spans = sentences(text)
    rows = [{"start": s.start, "end": s.end} for s in spans]
    result = {"models": {k: (d.name if d else None) for k, d in dirs.items()}, "sentences": rows,
              "entry": None, "shift": None, "topics": None, "patterns": None, "needs": None}
    if not spans:
        return result
    texts = [s.text for s in spans]

    if dirs["mood"]:
        for row, (v, a) in zip(rows, mood_predict(dirs["mood"], texts)):
            row["valence"], row["arousal"] = round(v, 3), round(a, 3)
        result["entry"] = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in ("valence", "arousal")}
        if len(rows) > 1:
            result["shift"] = {k: round(rows[-1][k] - rows[0][k], 3) for k in ("valence", "arousal")}

    if dirs["emotions"]:
        from .model import decide, predict_proba
        model, tok, _ = _load(str(dirs["emotions"]))
        for row, probs in zip(rows, predict_proba(model, tok, texts)):
            chosen = decide(probs, model.labels, model.thresholds)
            # decide() falls back to the single most likely label when none clears its threshold;
            # "above" says which labels really did (the app only uses those, see backend/app/emotions.py).
            row["emotions"] = [{"label": l, "p": round(probs[model.labels.index(l)], 3),
                                "above": probs[model.labels.index(l)] >= model.thresholds[model.labels.index(l)]}
                               for l in chosen]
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
    if dirs["patterns"]:
        from .patterns import LABELS
        pm = _load_patterns(str(dirs["patterns"]))
        found = []
        for row, probs in zip(rows, pm.predict_proba(texts)):
            for lab, p, th in zip(LABELS, probs, pm.thresholds):
                if th is not None and p >= th:
                    found.append({"pattern": lab, "p": round(p, 3), "threshold": th,
                                  "start": row["start"], "end": row["end"]})
        result["patterns"] = found
    if dirs["needs"]:
        from .needs import entry_needs
        nli = _load_needs(str(dirs["needs"]))
        result["needs"] = {"labels": entry_needs(nli.sentence_scores(texts), [(s.start, s.end) for s in spans]),
                           "default_threshold": nli.threshold}
    return result
