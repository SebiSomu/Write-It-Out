"""F8 check on real entries: the topic model against the writer's own labels.

The topic model was scored on Lemotif pseudo-entries (ml/README.md), not on journal entries. Here
the writer labels their own entries with the 11 Lemotif topics, without seeing the model's
topics, and the model's entry topics (before any corrections) are scored against those labels with
the same metrics as ml/writeitout_ml/topics.py: per-topic precision/recall/F1, macro-F1 over the
topics that occur in the labels, micro-F1 and exact match.

With one labeller and tens of entries the numbers are rough, so a 95% bootstrap interval is
reported for macro-F1 and micro-F1, and topics with fewer than MIN_SUPPORT labelled entries are
listed as too few to judge (they still count in macro-F1, as in the ML evaluation).
"""
from __future__ import annotations

import hashlib
import random

TOPICS = ("exercise", "family", "food", "friends", "god", "health", "love", "recreation", "school", "sleep", "work")
MIN_SUPPORT = 5
BOOTSTRAP = 1000
SEED = 13


def order_key(entry_id: int) -> str:
    """A fixed shuffle of the entries, so labelling only some of them still gives a spread over
    time rather than just the oldest or newest."""
    return hashlib.sha256(f"topic-labels:{entry_id}".encode()).hexdigest()


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def metrics(preds: list[set[str]], gold: list[set[str]]) -> dict | None:
    if not gold:
        return None
    per, TP, FP, FN = {}, 0, 0, 0
    for t in TOPICS:
        tp = sum(t in p and t in g for p, g in zip(preds, gold))
        fp = sum(t in p and t not in g for p, g in zip(preds, gold))
        fn = sum(t not in p and t in g for p, g in zip(preds, gold))
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        p, r, f = _prf(tp, fp, fn)
        per[t] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
                  "support": tp + fn, "predicted": tp + fp}
    present = [t for t in TOPICS if per[t]["support"]]
    return {
        "n": len(gold),
        "macro_f1": round(sum(per[t]["f1"] for t in present) / len(present), 3) if present else None,
        "macro_over": len(present),
        "micro_f1": round(_prf(TP, FP, FN)[2], 3),
        "exact_match": round(sum(p == g for p, g in zip(preds, gold)) / len(gold), 3),
        "per_topic": per,
    }


def bootstrap(preds: list[set[str]], gold: list[set[str]], key: str) -> tuple[float, float] | None:
    """95% percentile interval for metrics()[key], resampling entries."""
    if len(gold) < 10:
        return None
    rng = random.Random(SEED)
    vals = []
    for _ in range(BOOTSTRAP):
        idx = [rng.randrange(len(gold)) for _ in gold]
        m = metrics([preds[i] for i in idx], [gold[i] for i in idx])
        if m and m[key] is not None:
            vals.append(m[key])
    vals.sort()
    return round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)


def evaluate(preds: list[set[str]], gold: list[set[str]]) -> dict | None:
    m = metrics(preds, gold)
    if m is None:
        return None
    m["macro_f1_ci"] = bootstrap(preds, gold, "macro_f1")
    m["micro_f1_ci"] = bootstrap(preds, gold, "micro_f1")
    m["too_few"] = [t for t in TOPICS if 0 < m["per_topic"][t]["support"] < MIN_SUPPORT]
    m["min_support"] = MIN_SUPPORT
    return m
