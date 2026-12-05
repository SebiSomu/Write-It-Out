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

# Needs (24 NLI passes per sentence) runs under its own lock, so it never holds up the fast parts
# that other pages are waiting for. Within each group one computation at a time: loading a model
# twice isn't worth it. Reading, merging and writing the cached row is a separate short step.
_fast_lock = threading.Lock()
_needs_lock = threading.Lock()
_write_lock = threading.RLock()
SLOW = ("needs",)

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


# The analysis is cached in parts, one per model, so a page can ask only for what it shows: the
# feeling page needs emotions (seconds), the entry page shows mood and topics before needs (the
# slow one) arrives. Which fields each part fills in:
KINDS = ("mood", "emotions", "topics", "patterns", "needs")
FAST = ("mood", "emotions", "topics", "patterns")
ENTRY_KEYS = {"mood": ("entry", "shift"), "emotions": (), "topics": ("topics",), "patterns": ("patterns",),
              "needs": ("needs",)}
SENTENCE_KEYS = {"mood": ("valence", "arousal"), "emotions": ("emotions",)}


def parse_parts(text: str | None) -> tuple[str, ...]:
    """'mood,emotions' -> ('mood', 'emotions'); None or '' -> every part. Unknown names raise."""
    if not text:
        return KINDS
    parts = tuple(dict.fromkeys(p.strip() for p in text.split(",") if p.strip()))
    bad = [p for p in parts if p not in KINDS]
    if bad:
        raise ValueError(f"unknown analysis part(s): {', '.join(bad)}")
    return parts


def run(text: str, only: tuple[str, ...] | None = None) -> dict:
    inference = _ml()
    try:
        return inference.analyze(text) if only is None else inference.analyze(text, only=tuple(only))
    except inference.ModelNotTrained as e:
        raise Unavailable(str(e)) from e


def _stored(con, entry_id: int, body: str, models: dict) -> tuple[dict | None, dict]:
    """The cached result and the model names it was made with, if it is for this exact text and
    sentence splitting; else (None, {})."""
    row = con.execute("SELECT text_hash, models, result FROM analyses WHERE entry_id = ?", (entry_id,)).fetchone()
    if row is None or row["text_hash"] != text_hash(body):
        return None, {}
    made_with = json.loads(row["models"])
    if made_with.get("segmenter") != models.get("segmenter"):
        return None, {}
    return json.loads(row["result"]), made_with


def _fresh(made_with: dict, models: dict) -> set[str]:
    """Parts whose stored result came from the model in use now. A kind with no model now is
    'fresh' too: there is nothing to compute, and its fields are cleared in _view."""
    return {k for k in KINDS if models.get(k) is None or (k in made_with and made_with[k] == models[k])}


def _view(result: dict, fresh: set[str], models: dict) -> dict:
    """The stored result with every part that isn't fresh (or has no model) emptied, and
    `pending`: parts that have a model but aren't computed yet."""
    out = dict(result)
    out["sentences"] = [dict(s) for s in result.get("sentences", [])]
    for k in KINDS:
        if k in fresh and models.get(k) is not None:
            continue
        for key in ENTRY_KEYS[k]:
            out[key] = None
        for s in out["sentences"]:
            for key in SENTENCE_KEYS.get(k, ()):
                s.pop(key, None)
    out["models"] = {k: (models.get(k) if k in fresh else None) for k in KINDS}
    out["pending"] = [k for k in KINDS if models.get(k) is not None and k not in fresh]
    return out


def _merge(base: dict | None, new: dict, parts: tuple[str, ...]) -> dict:
    """Put the fields of `parts` from `new` into `base`. Same text and splitting, so sentences
    line up one to one; if they somehow don't, `new` replaces `base`."""
    if base is None or [(s["start"], s["end"]) for s in base.get("sentences", [])] != \
            [(s["start"], s["end"]) for s in new.get("sentences", [])]:
        base = {"sentences": [{"start": s["start"], "end": s["end"]} for s in new.get("sentences", [])],
                **{key: None for k in KINDS for key in ENTRY_KEYS[k]}}
    out = dict(base)
    out["sentences"] = [dict(s) for s in base["sentences"]]
    for k in parts:
        for key in ENTRY_KEYS[k]:
            out[key] = new.get(key)
        for mine, theirs in zip(out["sentences"], new.get("sentences", [])):
            for key in SENTENCE_KEYS.get(k, ()):
                if key in theirs:
                    mine[key] = theirs[key]
                else:
                    mine.pop(key, None)
    return out


def cached(con, entry_id: int, body: str, models: dict, parts: tuple[str, ...] = KINDS) -> dict | None:
    """The stored analysis if the requested parts were made from this exact text with the models in
    use now, else None. Parts not requested may be missing or stale (see `pending`)."""
    result, made_with = _stored(con, entry_id, body, models)
    if result is None:
        return None
    fresh = _fresh(made_with, models)
    if any(k not in fresh for k in parts):
        return None
    return _view(result, fresh, models)


def _missing(con, entry_id: int, body: str, models: dict, parts: tuple[str, ...]):
    result, made_with = _stored(con, entry_id, body, models)
    fresh = _fresh(made_with, models) if result is not None else {k for k in KINDS if models.get(k) is None}
    return result, made_with, fresh, tuple(k for k in KINDS if k in parts and k not in fresh)


def get(con, entry_id: int, body: str, parts: tuple[str, ...] = KINDS) -> dict:
    """The requested parts, from the cache where fresh, computing only the rest. Raises Unavailable.
    Parts not requested come back too if they are already cached, else they are listed in
    `pending`. The fast parts and needs are computed under separate locks (see above)."""
    models = current_models()
    with _write_lock:
        result, made_with, fresh, todo = _missing(con, entry_id, body, models, parts)
    groups = [(g, lock) for g, lock in ((tuple(k for k in todo if k not in SLOW), _fast_lock),
                                        (tuple(k for k in todo if k in SLOW), _needs_lock)) if g]
    for group, lock in groups:
        with lock:
            with _write_lock:  # another request may have computed these while we waited
                _, _, _, group = _missing(con, entry_id, body, models, group)
            if not group:
                continue
            new = run(body, only=group)
            with _write_lock:
                result, made_with, fresh, _ = _missing(con, entry_id, body, models, ())
                result = _merge(result, new, group)
                made_with = {"segmenter": models.get("segmenter"),
                             **{k: made_with[k] for k in KINDS
                                if k in fresh and k in made_with and models.get(k) is not None},
                             **{k: models[k] for k in group}}
                con.execute(
                    "INSERT INTO analyses (entry_id, text_hash, models, result, created_at) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT (entry_id) DO UPDATE SET text_hash = excluded.text_hash, models = excluded.models, "
                    "result = excluded.result, created_at = excluded.created_at",
                    (entry_id, text_hash(body), json.dumps(made_with), json.dumps(result),
                     datetime.now(timezone.utc).isoformat(timespec="seconds")))
                con.commit()  # so other requests see it as soon as the lock is released
    with _write_lock:
        result, made_with, fresh, _ = _missing(con, entry_id, body, models, ())
    if result is None:  # every requested part has no model, and nothing is stored
        result = {"sentences": [], **{key: None for k in KINDS for key in ENTRY_KEYS[k]}}
    return _view(result, fresh, models)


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
