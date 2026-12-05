"""Evaluation: Pearson r, MAE and RMSE for valence and arousal.

    python -m writeitout_ml.evaluate --model mean --on emobank-test
    python -m writeitout_ml.evaluate --model checkpoints/mood-2026-12-03 --on eval-set
"""
import argparse
import json
import math
from datetime import datetime, timezone
from statistics import fmean

from scipy.stats import pearsonr

from .data import Example, load_emobank, load_eval_set

DIMS = ("valence", "arousal")


def metrics(preds: list[tuple[float, float]], gold: list[Example]) -> dict:
    if len(preds) != len(gold):
        raise ValueError("preds and gold differ in length")
    out = {"n": len(gold)}
    for i, dim in enumerate(DIMS):
        p = [x[i] for x in preds]
        g = [getattr(e, dim) for e in gold]
        err = [a - b for a, b in zip(p, g)]
        r = None
        if len(set(p)) > 1 and len(set(g)) > 1:  # r is undefined for a constant prediction
            r = float(pearsonr(p, g).statistic)
        out[dim] = {
            "pearson_r": None if r is None else round(r, 3),
            "mae": round(fmean(abs(e) for e in err), 3),
            "rmse": round(math.sqrt(fmean(e * e for e in err)), 3),
        }
    return out


class MeanBaseline:
    """Predicts the training-set mean for every sentence. The floor any model must beat."""

    def __init__(self, train: list[Example]):
        self.v = fmean(e.valence for e in train)
        self.a = fmean(e.arousal for e in train)

    def predict(self, texts: list[str]) -> list[tuple[float, float]]:
        return [(self.v, self.a)] * len(texts)


TEST_SETS = {
    "emobank-test": ("EmoBank writer ratings, official test split", lambda: load_emobank("test")),
    "emobank-dev": ("EmoBank writer ratings, official dev split", lambda: load_emobank("dev")),
    "eval-set": ("Write It Out eval set (labels by Claude, an LLM, not humans)", load_eval_set),
}


def run(model: str, on: str) -> dict:
    description, load = TEST_SETS[on]
    gold = load()
    texts = [e.text for e in gold]
    if model == "mean":
        preds = MeanBaseline(load_emobank("train")).predict(texts)
        model_info = {"model": "mean baseline (EmoBank writer train mean)"}
    else:
        import json
        from pathlib import Path
        from .inference import mood_predict
        meta = json.loads((Path(model) / "model.json").read_text(encoding="utf-8"))
        preds = mood_predict(Path(model), texts)  # honours a gated checkpoint, as the app does
        model_info = {"model": str(model), "encoder": meta["encoder"],
                      **({"gate": meta["gate"], "base": meta["base"]} if meta.get("gate") else {})}
    return {**model_info, "test_set": on, "test_set_description": description,
            "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **metrics(preds, gold)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="'mean' or a checkpoint directory")
    ap.add_argument("--on", choices=sorted(TEST_SETS), default="emobank-test")
    args = ap.parse_args()
    print(json.dumps(run(args.model, args.on), indent=2))


if __name__ == "__main__":
    main()
