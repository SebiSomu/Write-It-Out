"""Fine-tune the F6 thinking-pattern classifier on Therapist Q&A sentences.

    python -m writeitout_ml.train_patterns            # ~1–2 h on CPU with the defaults

Distorted sentences are rare (about 1 in 9), so each epoch uses every distorted sentence plus a
fresh random sample of NEG_RATIO times as many other sentences. The best epoch is chosen by dev
macro average precision; per-pattern thresholds are then tuned on dev for precision. Thinking Trap
is never touched here: it is the cross-dataset test.
"""
import argparse
import json
import random
import time
from datetime import date
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .model import DEFAULT_ENCODER, PatternClassifier, predict_proba
from .paths import CHECKPOINTS_DIR
from .patterns import LABELS, Unit, load_tqa, metrics, precision_thresholds
from .train import set_seed

NEG_RATIO = 3


def targets(batch: list[Unit], device: str) -> torch.Tensor:
    y = torch.zeros(len(batch), len(LABELS), device=device)
    for i, u in enumerate(batch):
        for l in u.labels:
            y[i, LABELS.index(l)] = 1.0
    return y


def epoch_sample(train_set: list[Unit], rng: random.Random, neg_ratio: int = NEG_RATIO) -> list[Unit]:
    pos = [u for u in train_set if u.labels]
    neg = [u for u in train_set if not u.labels]
    picked = pos + rng.sample(neg, min(len(neg), neg_ratio * len(pos)))
    rng.shuffle(picked)
    return picked


def train(model: PatternClassifier, tokenizer, train_set: list[Unit], dev_set: list[Unit], *,
          epochs: int = 4, lr: float = 3e-5, batch_size: int = 32, warmup: float = 0.06, seed: int = 13,
          device: str = "cpu", out_dir: Path | None = None, log_every: int = 25, neg_ratio: int = NEG_RATIO) -> dict:
    set_seed(seed)
    rng = random.Random(seed)
    model.to(device)
    per_epoch = len(epoch_sample(train_set, random.Random(0), neg_ratio))
    total = epochs * ((per_epoch + batch_size - 1) // batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    loss_fn = nn.BCEWithLogitsLoss()
    history, best, step, best_epoch = [], float("-inf"), 0, None
    started = time.time()

    for epoch in range(epochs):
        model.train()
        data = epoch_sample(train_set, rng, neg_ratio)
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]
            enc = tokenizer([u.text for u in batch], padding=True, truncation=True,
                            max_length=model.max_length, return_tensors="pt").to(device)
            loss = loss_fn(model(enc["input_ids"], enc["attention_mask"]), targets(batch, device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % log_every == 0 or step == total:
                spent = time.time() - started
                print(f"epoch {epoch + 1}/{epochs}  step {step}/{total}  loss {loss.item():.4f}  "
                      f"elapsed {spent / 60:.1f} min  left ~{spent / step * (total - step) / 60:.1f} min", flush=True)
        print(f"epoch {epoch + 1}: scoring the dev split...", flush=True)
        probs = predict_proba(model, tokenizer, [u.text for u in dev_set], device=device)
        dev = metrics(probs, dev_set, [None] * len(LABELS))
        score = dev["macro_ap"]
        history.append({"epoch": epoch + 1, "dev_macro_ap": score, "dev_detection_ap": dev["detection"]["ap"],
                        "dev_type_top1": dev["type_top1_accuracy"]})
        print(f"epoch {epoch + 1}: dev macro AP {score}  detection AP {dev['detection']['ap']}  "
              f"type top-1 {dev['type_top1_accuracy']}  (best so far {max(best, score)})", flush=True)
        if out_dir is not None and score > best:
            best, best_epoch = score, epoch + 1
            model.thresholds = precision_thresholds(probs, dev_set)
            model.save(out_dir, tokenizer, extra={
                "backend": "encoder", "trained_on": "therapist-qa train (Shreevastava & Foltz 2021)",
                "selected_on": "therapist-qa dev (macro AP)", "thresholds_tuned_on": "therapist-qa dev (precision)",
                "epoch": epoch + 1, "dev_macro_ap": score, "seed": seed, "lr": lr, "batch_size": batch_size,
                "neg_ratio": neg_ratio, "torch": torch.__version__})

    report = {"history": history, "best_dev_macro_ap": None if best == float("-inf") else best, "best_epoch": best_epoch,
              "train_sentences": len(train_set), "dev_sentences": len(dev_set), "seconds": round(time.time() - started, 1)}
    if out_dir is not None:
        (Path(out_dir) / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=64)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", type=Path, default=CHECKPOINTS_DIR / f"patterns-{date.today().isoformat()}")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"training on {device} with {torch.get_num_threads()} CPU threads", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = PatternClassifier.from_pretrained_encoder(args.encoder, args.max_length)
    report = train(model, tokenizer, load_tqa("train"), load_tqa("dev"), epochs=args.epochs, lr=args.lr,
                   batch_size=args.batch_size, seed=args.seed, device=device, out_dir=args.out)
    print(json.dumps({"out": str(args.out), "best_dev_macro_ap": report["best_dev_macro_ap"],
                      "best_epoch": report["best_epoch"]}, indent=2))


if __name__ == "__main__":
    main()
