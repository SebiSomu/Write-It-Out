"""F5 emotions: feeling-word suggestions for "Name the feeling" (F2).

Per the plan, emotion labels only help pick between nearby feeling words; the app never shows
them as a verdict. So the model's per-sentence GoEmotions labels are turned into a few words from
the F2 vocabulary that the writer may pick, ignore, or replace with their own.

Which emotions may suggest words is decided from the checkpoint's own dev scores
("dev_per_label" in model.json), never from a test set and never from the eval set:
an emotion is used when its dev precision is at least MIN_PRECISION over at least MIN_SUPPORT
dev examples. Both numbers are choices, not fitted. The dev precision is optimistic, because the
per-label thresholds were tuned on the same split; ml/README.md reports the test precision too.

Which words each emotion points to (EMOTION_WORDS) is our own mapping onto the F2 word list, a
design choice like the word list itself. Neutral points to no word.
"""
from __future__ import annotations

import json

MIN_PRECISION = 0.5
MIN_SUPPORT = 20
MAX_HINTS = 3

# GoEmotions label -> F2 words (all from feelings.WORDS, the How We Feel grid; checked by a test).
# A design choice: the closest grid words in meaning. Empty: no good word.
EMOTION_WORDS: dict[str, tuple[str, ...]] = {
    "admiration": ("inspired", "amazed"),
    "amusement": ("playful", "cheerful", "delighted"),
    "anger": ("angry", "furious", "irritated"),
    "annoyance": ("annoyed", "irritated", "frustrated", "peeved"),
    "approval": (),
    "caring": ("compassionate", "sympathetic", "empathetic"),
    "confusion": ("confused", "lost"),
    "curiosity": ("curious",),
    "desire": ("eager", "motivated", "wishful"),
    "disappointment": ("disappointed", "discouraged", "disheartened"),
    "disapproval": (),
    "disgust": ("disgusted", "repulsed"),
    "embarrassment": ("embarrassed", "ashamed", "humiliated"),
    "excitement": ("excited", "thrilled", "enthusiastic"),
    "fear": ("scared", "frightened", "anxious", "worried"),
    "gratitude": ("grateful", "thankful"),
    "grief": ("sad", "forlorn", "despair"),
    "joy": ("happy", "joyful", "delighted"),
    "love": ("loved", "connected"),
    "nervousness": ("nervous", "anxious", "worried", "tense"),
    "optimism": ("hopeful", "optimistic", "confident"),
    "pride": ("proud", "accomplished"),
    "realization": (),
    "relief": ("relieved",),
    "remorse": ("guilty", "ashamed"),
    "sadness": ("sad", "down", "glum"),
    "surprise": ("surprised", "shocked", "amazed"),
    "neutral": (),
}


def usable(dev_per_label: dict | None) -> list[str]:
    """Emotions whose dev scores pass the rule and that point to at least one word."""
    if not dev_per_label:
        return []
    return [lab for lab, s in dev_per_label.items()
            if EMOTION_WORDS.get(lab) and s.get("support", 0) >= MIN_SUPPORT
            and s.get("precision", 0) >= MIN_PRECISION]


def model_meta() -> dict | None:
    """The emotions checkpoint's model.json, or None if there is no emotions model."""
    from . import analysis
    try:
        d = analysis._ml().model_dir("emotions")
    except analysis.Unavailable:
        return None
    if d is None:
        return None
    try:
        return json.loads((d / "model.json").read_text(encoding="utf-8")) | {"name": d.name}
    except (OSError, ValueError):
        return None


def hints(result: dict, meta: dict | None) -> dict | None:
    """Suggested feeling words for one analysed entry, with the sentences behind them.

    None when there is no emotions model. Only labels that cleared their own threshold count
    (the model falls back to its top label otherwise). Emotions are ranked by how many sentences
    show them, then by the highest probability; at most MAX_HINTS are returned."""
    if meta is None or not result.get("models", {}).get("emotions"):
        return None
    allowed = usable(meta.get("dev_per_label"))
    found: dict[str, list[dict]] = {}
    for s in result.get("sentences", []):
        for e in s.get("emotions") or []:
            if e.get("above") and e["label"] in allowed:
                found.setdefault(e["label"], []).append({"start": s["start"], "end": s["end"], "p": e["p"]})
    ranked = sorted(found.items(), key=lambda kv: (-len(kv[1]), -max(x["p"] for x in kv[1]), kv[0]))
    out, seen = [], set()
    for lab, sents in ranked[:MAX_HINTS]:
        words = [w for w in EMOTION_WORDS[lab] if w not in seen]
        seen.update(words)
        if words:
            out.append({"emotion": lab, "words": words, "sentences": sorted(sents, key=lambda x: -x["p"])})
    dev = meta.get("dev_per_label") or {}
    return {
        "model": meta["name"],
        "hints": out,
        "usable": [{"emotion": lab, "precision": dev[lab]["precision"], "support": dev[lab]["support"]}
                   for lab in sorted(allowed, key=lambda l: -dev[l]["precision"])],
        "rule": {"min_precision": MIN_PRECISION, "min_support": MIN_SUPPORT},
        "missing_dev_scores": not meta.get("dev_per_label"),
    }
