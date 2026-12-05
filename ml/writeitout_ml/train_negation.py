"""Fine-tune an existing mood model so negated feelings land where they should.

    python -m writeitout_ml.train_negation --base checkpoints/mood-2026-12-03

Why: EmoBank has almost no first-person negated feelings ("I'm not stressed anymore"), so the mood
model reads them as about neutral. This adds backend/datasets/mood/negation_aug.csv: 220 sentences
written by Claude (an LLM) on 2026-12-05, each tagged with a rule; the rule sets the valence target.
The targets are choices, anchored on the base model's own scale, not human ratings:

    resolved            3.5  an unpleasant feeling that has ended ("anymore", "no longer", "stopped");
                             between the base model's "I feel fine." (3.29) and "I feel relieved." (3.78)
    denied_unpleasant   3.2  an unpleasant feeling denied ("I wasn't scared"); top of EmoBank's human
                             ratings for "no regret" (3.0-3.2)
    denied_pleasant     2.6  a pleasant feeling denied ("I didn't enjoy it"); near the base model's
                             mean for such sentences (2.49)
    still_unpleasant    2.2  negation that keeps things unpleasant ("I can't stop worrying"); so the
                             model can't learn "negation means pleasant"

Arousal is not trained on these rows (its loss is masked); EmoBank rows train both.

Training mixes the augmentation (every 5th row per rule held out as aug-dev, the rest repeated
--repeat times) with --replay EmoBank train rows so the model keeps what it knew.

The saved model is used *gated* (decided 2026-12-05, after three ungated runs each cost ~0.014
EmoBank dev valence r and were rejected, see ml/README.md): the base model scores every sentence, and
only sentences with a negation cue (negcue.py) take their valence from this model. Arousal always
comes from the base model. The checkpoint's model.json records "gate": "negation" and the base.

Decided before the gated run:
- epoch choice: lowest aug-dev valence MAE among epochs whose *gated* EmoBank dev valence r is at
  most 0.01 below the base model's (arousal is the base's, so unchanged); if none qualifies,
  nothing is saved.
- keep the new model only if EmoBank *test* valence r drops by at most 0.01 and MAE rises by at most
  0.01 (checked with evaluate.py after training, not here).
The negation test pairs (eval_set/negation_pairs.csv) were also written by Claude, so a gain there is
flattered; they are not used for any choice.
"""
import argparse
import csv
import json
import random
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from .data import Example, load_emobank
from .evaluate import metrics
from .model import EncoderModel, predict
from .negcue import has_negation
from .paths import CHECKPOINTS_DIR, DATASETS_DIR

RULES = {"resolved": 3.5, "denied_unpleasant": 3.2, "denied_pleasant": 2.6, "still_unpleasant": 2.2}
AUG_PATH = DATASETS_DIR / "mood" / "negation_aug.csv"
MAX_DEV_DROP = 0.01


def load_aug(path: Path = AUG_PATH) -> tuple[list[dict], list[dict]]:
    """(train, dev) rows with a valence target; every 5th row of each rule goes to dev."""
    train, dev, seen = [], [], {}
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["rule"] not in RULES:
                raise ValueError(f"unknown rule {r['rule']!r} in {r['id']}")
            seen[r["rule"]] = seen.get(r["rule"], 0) + 1
            row = {"id": r["id"], "rule": r["rule"], "text": r["text"], "valence": RULES[r["rule"]]}
            (dev if seen[r["rule"]] % 5 == 0 else train).append(row)
    return train, dev


def aug_metrics(model, tokenizer, rows: list[dict], device: str) -> dict:
    preds = predict(model, tokenizer, [r["text"] for r in rows], device=device)
    v = np.array([p[0] for p in preds])
    t = np.array([r["valence"] for r in rows])
    by_rule = {rule: round(float(v[[r["rule"] == rule for r in rows]].mean()), 3)
               for rule in RULES if any(r["rule"] == rule for r in rows)}
    return {"n": len(rows), "valence_mae": round(float(np.abs(v - t).mean()), 3), "mean_by_rule": by_rule}


def dev_mean_r(m: dict) -> float:
    return (m["valence"]["pearson_r"] + m["arousal"]["pearson_r"]) / 2


def gated(base_preds: list, new_preds: list, texts: list[str]) -> list:
    """Base predictions, with valence from the new model where the sentence has a negation cue."""
    return [(n[0], b[1]) if has_negation(t) else b for b, n, t in zip(base_preds, new_preds, texts)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="mood checkpoint to start from")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--replay", type=int, default=100000, help="EmoBank train rows mixed in (default: all)")
    ap.add_argument("--repeat", type=int, default=4, help="times each augmentation row appears per epoch")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", type=Path, default=CHECKPOINTS_DIR / f"mood-{date.today().isoformat()}-neg")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, base_meta = EncoderModel.load(args.base, device)
    if base_meta.get("kind") != "mood":
        raise SystemExit("--base must be a mood checkpoint")

    aug_train, aug_dev = load_aug()
    emo_dev = load_emobank("dev")
    emo_train = load_emobank("train")
    replay = random.sample(emo_train, min(args.replay, len(emo_train)))
    # (text, valence, arousal or None)
    rows = [(e.text, e.valence, e.arousal) for e in replay] + \
           [(r["text"], r["valence"], None) for r in aug_train] * args.repeat

    print(f"{len(aug_train)} augmentation rows x{args.repeat}, {len(replay)} EmoBank rows, "
          f"{len(aug_dev)} aug-dev rows; scoring the base model...", flush=True)
    dev_texts = [e.text for e in emo_dev]
    base_preds = predict(model, tokenizer, dev_texts, device=device)
    base_dev = metrics(base_preds, emo_dev)
    base_aug = aug_metrics(model, tokenizer, aug_dev, device)
    floor = base_dev["valence"]["pearson_r"] - MAX_DEV_DROP
    print(f"base: EmoBank dev valence r {base_dev['valence']['pearson_r']} arousal r {base_dev['arousal']['pearson_r']}, "
          f"aug-dev MAE {base_aug['valence_mae']}; {sum(map(has_negation, dev_texts))}/{len(dev_texts)} dev sentences "
          f"have a negation cue", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(rows) + args.batch_size - 1) // args.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    history, best, started = [], None, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(rows)
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            enc = tokenizer([b[0] for b in batch], padding=True, truncation=True,
                            max_length=model.max_length, return_tensors="pt").to(device)
            out = model(enc["input_ids"], enc["attention_mask"])
            target = torch.tensor([[b[1], b[2] if b[2] is not None else 0.0] for b in batch], device=device)
            mask = torch.tensor([[1.0, 1.0 if b[2] is not None else 0.0] for b in batch], device=device)
            loss = (((out - target) ** 2) * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        new_preds = predict(model, tokenizer, dev_texts, device=device)
        dev = metrics(new_preds, emo_dev)
        gdev = metrics(gated(base_preds, new_preds, dev_texts), emo_dev)
        aug = aug_metrics(model, tokenizer, aug_dev, device)
        ok = gdev["valence"]["pearson_r"] >= floor
        history.append({"epoch": epoch, "emobank_dev_ungated": dev, "emobank_dev_gated": gdev, "aug_dev": aug,
                        "within_dev_floor": ok})
        print(f"epoch {epoch}: gated EmoBank dev valence r {gdev['valence']['pearson_r']} MAE {gdev['valence']['mae']} "
              f"(floor {floor:.3f}{'' if ok else ', BELOW'}; ungated {dev['valence']['pearson_r']})  "
              f"aug-dev MAE {aug['valence_mae']}  by rule {aug['mean_by_rule']}  "
              f"[{(time.time() - started) / 60:.1f} min]", flush=True)
        if ok and (best is None or aug["valence_mae"] < best):
            best = aug["valence_mae"]
            model.save(args.out, tokenizer, extra={
                "trained_on": f"{base_meta.get('trained_on')}, then negation_aug.csv (Claude-written, rule targets) "
                              f"+ {len(replay)} EmoBank train rows",
                "selected_on": "negation_aug dev MAE, subject to gated EmoBank dev valence r >= base - 0.01",
                "gate": "negation", "base": str(Path(args.base).name), "epoch": epoch,
                "dev": gdev, "dev_ungated": dev, "aug_dev": aug,
                "rules": RULES, "seed": args.seed, "lr": args.lr, "batch_size": args.batch_size,
                "torch": torch.__version__})

    report = {"base_emobank_dev": base_dev, "base_aug_dev": base_aug, "history": history,
              "saved": best is not None, "seconds": round(time.time() - started, 1)}
    if best is None:
        print("no epoch stayed within the EmoBank dev floor; nothing saved", flush=True)
    else:
        (args.out / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"out": str(args.out), "aug_dev_mae": best}), flush=True)


if __name__ == "__main__":
    main()
