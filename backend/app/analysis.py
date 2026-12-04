"""Model analysis of an entry (F3 mood, F5 emotions), cached in the encrypted journal.

The models live in the separate `writeitout_ml` package (../ml). The backend runs without it:
if the package, torch, or a trained checkpoint is missing, analysis reports itself as
unavailable and says why, instead of guessing.

Results are cached per entry together with a hash of the text and the names of the models that
produced them, so editing the entry or training a new model makes the cache stale and it is
recomputed on the next request.
"""
import hashlib
import json
import threading
from datetime import datetime, timezone

# Only one analysis at a time: model loading isn't worth doing twice, and parallel CPU
# inference just makes every request slower.
_lock = threading.Lock()


class Unavailable(Exception):
    pass


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ml():
    try:
        from writeitout_ml import inference
    except ImportError as e:  # package or torch not installed in this environment
        raise Unavailable(
            "The analysis models aren't installed in the backend's Python environment "
            f"({e.name or e}). Install them with: pip install -e ../ml") from e
    return inference


def current_models() -> dict[str, str | None]:
    """Names of the checkpoints analyze() would use right now. Raises Unavailable."""
    inference = _ml()
    found = {k: inference.model_dir(k) for k in inference.KINDS}
    if not any(found.values()):
        raise Unavailable("No model has been trained yet. See ml/README.md to train one.")
    out = {k: (d.name if d else None) for k, d in found.items()}
    try:  # how entries are split into sentences; a change makes cached analyses stale
        from writeitout_ml.segment import VERSION
        out["segmenter"] = VERSION
    except ImportError:
        pass
    return out


def run(text: str) -> dict:
    inference = _ml()
    with _lock:
        try:
            return inference.analyze(text)
        except inference.ModelNotTrained as e:
            raise Unavailable(str(e)) from e


def cached(con, entry_id: int, body: str, models: dict) -> dict | None:
    """The stored analysis if it was made from this exact text with these models, else None."""
    row = con.execute("SELECT text_hash, models, result FROM analyses WHERE entry_id = ?", (entry_id,)).fetchone()
    if row is not None and row["text_hash"] == text_hash(body) and json.loads(row["models"]) == models:
        return json.loads(row["result"])
    return None


def get(con, entry_id: int, body: str) -> dict:
    """Cached analysis if still fresh, else compute and store it. Raises Unavailable."""
    models = current_models()
    h = text_hash(body)
    hit = cached(con, entry_id, body, models)
    if hit is not None:
        return hit
    result = run(body)
    con.execute(
        "INSERT INTO analyses (entry_id, text_hash, models, result, created_at) VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT (entry_id) DO UPDATE SET text_hash = excluded.text_hash, models = excluded.models, "
        "result = excluded.result, created_at = excluded.created_at",
        (entry_id, h, json.dumps(models), json.dumps(result),
         datetime.now(timezone.utc).isoformat(timespec="seconds")))
    return result


def about() -> dict:
    """What each model in use was trained on and how it scored on its dev split, read from the
    checkpoint's model.json, so the app can say how far to trust it without hard-coding numbers."""
    inference = _ml()
    out = {}
    for kind in inference.KINDS:
        d = inference.model_dir(kind)
        if d is None:
            continue
        try:
            meta = json.loads((d / "model.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out[kind] = {"name": d.name, "trained_on": meta.get("trained_on"), "epoch": meta.get("epoch"),
                     "dev": meta.get("dev")}
    return out


def final_topics(model_topics: list[dict], overrides: dict[str, bool]) -> set[str]:
    """The model's topics with the writer's corrections applied; corrections win."""
    found = {t["topic"] for t in model_topics}
    return {t for t in found | set(overrides) if overrides.get(t, t in found)}
