"""Negation check: does each model's output move the right way when a sentence is negated?

The pairs are in backend/datasets/eval_set/negation_pairs.csv. Claude (an LLM) wrote them by hand
on 2026-12-04: they are not from a corpus and were not labelled by people. Each row is one
sentence and the same sentence negated ("I'm happy" / "I'm not happy"), grouped by the kind of
negation (not, contraction, never, nothing, nobody, no, no_longer, hardly).

What is checked, per model (a model that isn't trained is skipped, never faked):
- mood: pairs with mood=pos should lose valence when negated, pairs with mood=neg should gain it.
  Graded on direction only. "I'm not happy" is not the opposite of "I'm happy", so a sign flip
  isn't required. Where the negated sentence lands is reported too (not graded), using the app's
  own wording rule (frontend/src/lib/mood.ts: within 0.2 of 3.0 is "about neutral"): a negated
  unpleasant sentence the app still calls "reads unpleasant" is what a writer would notice.
- emotions: the named GoEmotions label's probability should drop. "Dropped" counts the pairs
  where the label was chosen for the affirmed sentence and isn't chosen for the negated one.
- needs: the named need's score should drop. "Below threshold" counts the pairs where the
  affirmed sentence reached the default threshold and the negated one doesn't. The opposite
  label of the same need (satisfied <-> frustrated) is printed too, but not graded, since
  "I didn't feel free" doesn't have to mean "I felt forced".

Patterns aren't checked: no pattern reaches its precision threshold, so the app shows none.
Topics aren't checked: negation rarely changes what an entry is about.

    python -m writeitout_ml.negation                     # every trained model
    python -m writeitout_ml.negation --only mood needs --json out.json
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from .paths import DATASETS_DIR

PAIRS_FILE = DATASETS_DIR / "eval_set" / "negation_pairs.csv"
OPPOSITE = {"satisfied": "frustrated", "frustrated": "satisfied"}
NEUTRAL, LEVEL = 3.0, 0.2   # as in frontend/src/lib/mood.ts


def reads(v: float) -> str:
    return "pleasant" if v >= NEUTRAL + LEVEL else "unpleasant" if v <= NEUTRAL - LEVEL else "about neutral"


def load_pairs(path: Path | None = None) -> list[dict]:
    with open(path or PAIRS_FILE, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if not r["affirmed"].strip() or not r["negated"].strip():
            raise ValueError(f"pair {r['id']} has an empty sentence")
        if r["mood"] not in ("", "pos", "neg"):
            raise ValueError(f"pair {r['id']}: mood must be pos, neg or empty")
    return rows


def _summary(results: list[dict]) -> dict:
    """results: dicts with id, category, ok (bool), shift (expected-direction change, >0 is right)."""
    by_cat = defaultdict(list)
    for r in results:
        by_cat[r["category"]].append(r)
    def agg(rs):
        return {"n": len(rs), "right_way": sum(r["ok"] for r in rs),
                "mean_shift": round(sum(r["shift"] for r in rs) / len(rs), 3) if rs else None}
    return {**agg(results), "by_category": {c: agg(rs) for c, rs in sorted(by_cat.items())},
            "wrong": [r for r in results if not r["ok"]]}


def score_mood(pairs: list[dict], valence) -> dict:
    """valence(texts) -> list of floats. Shift is in the expected direction, on the 1-5 scale."""
    rows = [p for p in pairs if p["mood"]]
    vals = valence([p["affirmed"] for p in rows] + [p["negated"] for p in rows])
    aff, neg = vals[:len(rows)], vals[len(rows):]
    results = []
    for p, a, n in zip(rows, aff, neg):
        shift = (a - n) if p["mood"] == "pos" else (n - a)
        results.append({"id": p["id"], "category": p["category"], "ok": shift > 0, "shift": round(shift, 3),
                        "affirmed": round(a, 3), "negated": round(n, 3), "text": p["negated"]})
    out = _summary(results)
    out["negated_reads"] = {side: {r: sum(1 for x, p in zip(results, rows) if p["mood"] == side and reads(x["negated"]) == r)
                                   for r in ("pleasant", "about neutral", "unpleasant")} for side in ("pos", "neg")}
    out["negated_mean"] = {side: round(sum(x["negated"] for x, p in zip(results, rows) if p["mood"] == side)
                                       / max(1, sum(p["mood"] == side for p in rows)), 3) for side in ("pos", "neg")}
    return out


def score_emotions(pairs: list[dict], proba, labels: list[str], thresholds: list[float]) -> dict:
    """proba(texts) -> per-text probability lists in `labels` order."""
    rows = [p for p in pairs if p["emotion"]]
    probs = proba([p["affirmed"] for p in rows] + [p["negated"] for p in rows])
    results, chosen, dropped = [], 0, 0
    for k, p in enumerate(rows):
        j = labels.index(p["emotion"])
        a, n = probs[k][j], probs[len(rows) + k][j]
        if a >= thresholds[j]:
            chosen += 1
            dropped += n < thresholds[j]
        results.append({"id": p["id"], "category": p["category"], "label": p["emotion"], "ok": n < a,
                        "shift": round(a - n, 3), "affirmed": round(a, 3), "negated": round(n, 3), "text": p["negated"]})
    return {**_summary(results), "chosen_when_affirmed": chosen, "dropped": dropped}


def score_needs(pairs: list[dict], sentence_scores, threshold: float) -> dict:
    """sentence_scores(texts) -> per-text {label: score} (needs.NliNeeds.sentence_scores)."""
    rows = [p for p in pairs if p["need"]]
    scores = sentence_scores([p["affirmed"] for p in rows] + [p["negated"] for p in rows])
    results, reached, fell = [], 0, 0
    for k, p in enumerate(rows):
        lab = p["need"]
        need, side = lab.rsplit("_", 1)
        other = f"{need}_{OPPOSITE[side]}"
        sa, sn = scores[k], scores[len(rows) + k]
        if sa[lab] >= threshold:
            reached += 1
            fell += sn[lab] < threshold
        results.append({"id": p["id"], "category": p["category"], "label": lab, "ok": sn[lab] < sa[lab],
                        "shift": round(sa[lab] - sn[lab], 3), "affirmed": round(sa[lab], 3),
                        "negated": round(sn[lab], 3), "opposite": other,
                        "opposite_affirmed": round(sa[other], 3), "opposite_negated": round(sn[other], 3),
                        "text": p["negated"]})
    return {**_summary(results), "threshold": threshold, "reached_when_affirmed": reached,
            "below_when_negated": fell, "rows": results}


def run(pairs: list[dict], only: set[str] | None = None) -> dict:
    from . import inference
    out: dict = {"pairs_file": str(PAIRS_FILE), "n_pairs": len(pairs), "models": {}}
    want = lambda k: only is None or k in only
    if want("mood") and (d := inference.model_dir("mood")):
        from .model import predict
        model, tok, _ = inference._load(str(d))
        out["models"]["mood"] = d.name
        out["mood"] = score_mood(pairs, lambda ts: [v for v, _ in predict(model, tok, ts)])
    if want("emotions") and (d := inference.model_dir("emotions")):
        from .model import predict_proba
        model, tok, _ = inference._load(str(d))
        out["models"]["emotions"] = d.name
        out["emotions"] = score_emotions(pairs, lambda ts: predict_proba(model, tok, ts),
                                         list(model.labels), list(model.thresholds))
    if want("needs") and (d := inference.model_dir("needs")):
        nli = inference._load_needs(str(d))
        out["models"]["needs"] = f"{d.name} ({nli.mode})"
        out["needs"] = score_needs(pairs, nli.sentence_scores, nli.threshold)
    return out


def report(out: dict) -> str:
    lines = [f"{out['n_pairs']} hand-written pairs (Claude, 2026-12-04), {out['pairs_file']}"]
    for kind in ("mood", "emotions", "needs"):
        if kind not in out:
            lines.append(f"\n{kind}: not trained, skipped")
            continue
        s = out[kind]
        unit = " valence (1-5)" if kind == "mood" else ""
        lines.append(f"\n{kind} [{out['models'][kind]}]: {s['right_way']}/{s['n']} moved the right way, "
                     f"mean shift {s['mean_shift']:+.3f}{unit}")
        if kind == "mood":
            for side, name in (("pos", "pleasant"), ("neg", "unpleasant")):
                r = s["negated_reads"][side]
                lines.append(f"  negated {name} sentences (mean {s['negated_mean'][side]:.2f}) now read: "
                             + ", ".join(f"{k} {v}" for k, v in r.items()))
        if kind == "emotions":
            lines.append(f"  label chosen for {s['chosen_when_affirmed']} affirmed sentences; "
                         f"dropped for {s['dropped']} of them when negated")
        if kind == "needs":
            lines.append(f"  reached {s['threshold']} for {s['reached_when_affirmed']} affirmed sentences; "
                         f"below it for {s['below_when_negated']} of them when negated")
        for c, a in s["by_category"].items():
            lines.append(f"  {c:<12} {a['right_way']:>2}/{a['n']:<2} mean shift {a['mean_shift']:+.3f}")
        for w in s["wrong"]:
            lines.append(f"  wrong way: {w['id']} {w['affirmed']:.3f} -> {w['negated']:.3f}  {w['text']}")
        if kind == "needs":
            lines.append("  opposite label (not graded): affirmed -> negated")
            for r in s["rows"]:
                lines.append(f"    {r['id']} {r['opposite']:<24} {r['opposite_affirmed']:.3f} -> {r['opposite_negated']:.3f}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=["mood", "emotions", "needs"])
    ap.add_argument("--pairs", type=Path)
    ap.add_argument("--json", type=Path, help="also write the full results here")
    args = ap.parse_args()
    out = run(load_pairs(args.pairs), set(args.only) if args.only else None)
    if args.pairs:
        out["pairs_file"] = str(args.pairs)
    print(report(out))
    if args.json:
        args.json.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
