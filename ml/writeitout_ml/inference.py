"""analyze(text): the one function the backend calls.

Returns per-sentence valence/arousal with character offsets, the entry average, and how
mood moved from the first sentence to the last. More analyses (emotions, markers, ...)
will be added to the same result later.
"""
import os
from functools import lru_cache
from pathlib import Path

from .paths import CHECKPOINTS_DIR
from .segment import sentences


class ModelNotTrained(RuntimeError):
    pass


def default_model_dir() -> Path:
    env = os.environ.get("WIO_MOOD_MODEL")
    if env:
        return Path(env)
    found = sorted(CHECKPOINTS_DIR.glob("mood-*/model.json"))
    if not found:
        raise ModelNotTrained(
            f"No trained mood model in {CHECKPOINTS_DIR}. Train one with `python -m writeitout_ml.train`.")
    return found[-1].parent  # newest by date in the name


@lru_cache(maxsize=2)
def _load(model_dir: str):
    from .model import MoodRegressor
    return MoodRegressor.load(Path(model_dir))


def analyze(text: str, model_dir: Path | None = None) -> dict:
    spans = sentences(text)
    model_dir = Path(model_dir) if model_dir else default_model_dir()
    if not spans:
        return {"model_version": model_dir.name, "sentences": [], "entry": None, "shift": None}
    from .model import predict
    model, tokenizer, _ = _load(str(model_dir))
    preds = predict(model, tokenizer, [s.text for s in spans])
    rows = [{"start": s.start, "end": s.end, "valence": round(v, 3), "arousal": round(a, 3)}
            for s, (v, a) in zip(spans, preds)]
    entry = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in ("valence", "arousal")}
    shift = ({k: round(rows[-1][k] - rows[0][k], 3) for k in ("valence", "arousal")} if len(rows) > 1 else None)
    return {"model_version": model_dir.name, "sentences": rows, "entry": entry, "shift": shift}
