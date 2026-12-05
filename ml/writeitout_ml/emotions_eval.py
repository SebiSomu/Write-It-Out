"""F5 evaluation: macro-F1 (every emotion counts equally), micro-F1, and per-label scores.

    python -m writeitout_ml.emotions_eval --model neutral --on goemotions-test
    python -m writeitout_ml.emotions_eval --model checkpoints/emotions-2026-12-03 --on eval-set
    python -m writeitout_ml.emotions_eval --model checkpoints/emotions-2026-12-04 --save-dev

--save-dev scores the dev split and stores the per-label scores in the checkpoint's model.json
("dev_per_label"). The app decides from them which emotions may suggest feeling words
(backend/app/emotions.py). New trainings store them by themselves.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .data import EMOTIONS, LabeledText, load_eval_set_emotions, load_goemotions


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def metrics(preds: list[list[str]], gold: list[LabeledText]) -> dict:
    if len(preds) != len(gold):
        raise ValueError("preds and gold differ in length")
    per, TP, FP, FN = {}, 0, 0, 0
    for label in EMOTIONS:
        tp = sum(label in p and label in g.labels for p, g in zip(preds, gold))
        fp = sum(label in p and label not in g.labels for p, g in zip(preds, gold))
        fn = sum(label not in p and label in g.labels for p, g in zip(preds, gold))
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        p, r, f = prf(tp, fp, fn)
        per[label] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "support": tp + fn}
    present = [l for l in EMOTIONS if per[l]["support"]]  # labels absent from gold can't be scored
    exact = sum(set(p) == set(g.labels) for p, g in zip(preds, gold)) / len(gold)
    return {
        "n": len(gold),
        "macro_f1": round(sum(per[l]["f1"] for l in present) / len(present), 3),
        "macro_over": f"{len(present)} labels present in gold",
        "micro_f1": round(prf(TP, FP, FN)[2], 3),
        "exact_match": round(exact, 3),
        "per_label": per,
    }


def tune_thresholds(probs: list[list[float]], gold: list[LabeledText], grid=None) -> list[float]:
    """Per-label threshold maximising that label's F1 on the given (dev) data."""
    grid = grid or [round(0.05 * i, 2) for i in range(1, 20)]
    out = []
    for j, label in enumerate(EMOTIONS):
        best_t, best_f = 0.5, -1.0
        for t in grid:
            tp = sum(p[j] >= t and label in g.labels for p, g in zip(probs, gold))
            fp = sum(p[j] >= t and label not in g.labels for p, g in zip(probs, gold))
            fn = sum(p[j] < t and label in g.labels for p, g in zip(probs, gold))
            f = prf(tp, fp, fn)[2]
            if f > best_f:
                best_t, best_f = t, f
        out.append(best_t)
    return out


TEST_SETS = {
    "goemotions-test": ("GoEmotions, official test split", lambda: load_goemotions("test")),
    "goemotions-dev": ("GoEmotions, official dev split", lambda: load_goemotions("dev")),
    "eval-set": ("Write It Out eval set (labels by Claude, an LLM, not humans)", load_eval_set_emotions),
}


def run(model: str, on: str) -> dict:
    description, load = TEST_SETS[on]
    gold = load()
    if model == "neutral":
        preds = [["neutral"]] * len(gold)
        info = {"model": "baseline: always 'neutral' (the most frequent GoEmotions label)"}
    else:
        from .model import EncoderModel, decide, predict_proba
        net, tok, meta = EncoderModel.load(model)
        probs = predict_proba(net, tok, [g.text for g in gold])
        preds = [decide(p, net.labels, net.thresholds) for p in probs]
        info = {"model": str(model), "encoder": meta["encoder"]}
    return {**info, "test_set": on, "test_set_description": description,
            "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **metrics(preds, gold)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="'neutral' or a checkpoint directory")
    ap.add_argument("--on", choices=sorted(TEST_SETS), default="goemotions-test")
    ap.add_argument("--per-label", action="store_true", help="include per-label scores")
    ap.add_argument("--save-dev", action="store_true",
                    help="score the dev split and save its per-label scores into the model's model.json")
    args = ap.parse_args()
    if args.save_dev:
        if args.model == "neutral":
            raise SystemExit("--save-dev needs a checkpoint directory")
        result = run(args.model, "goemotions-dev")
        path = Path(args.model) / "model.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["dev_per_label"] = result["per_label"]
        path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"saved dev per-label scores (n={result['n']}, macro-F1 {result['macro_f1']}) to {path}")
        return
    result = run(args.model, args.on)
    if not args.per_label:
        result.pop("per_label")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
