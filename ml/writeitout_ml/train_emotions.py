"""Fine-tune the F5 emotion classifier on GoEmotions. Not run yet.

    python -m writeitout_ml.train_emotions --epochs 3

Per-label thresholds are tuned on the dev split, which also selects the best epoch.
The test split and the eval set are only for reporting.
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

from .data import EMOTIONS, LabeledText, load_goemotions
from .emotions_eval import metrics, tune_thresholds
from .model import DEFAULT_ENCODER, EmotionClassifier, decide, predict_proba
from .paths import CHECKPOINTS_DIR
from .train import set_seed


def targets(batch: list[LabeledText], device: str) -> torch.Tensor:
    y = torch.zeros(len(batch), len(EMOTIONS), device=device)
    for i, ex in enumerate(batch):
        for label in ex.labels:
            y[i, EMOTIONS.index(label)] = 1.0
    return y


def train(model: EmotionClassifier, tokenizer, train_set: list[LabeledText], dev_set: list[LabeledText], *,
          epochs: int = 3, lr: float = 3e-5, batch_size: int = 32, warmup: float = 0.06, seed: int = 13,
          device: str = "cpu", out_dir: Path | None = None, max_steps: int | None = None,
          log_every: int = 25) -> dict:
    set_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = max_steps or epochs * ((len(train_set) + batch_size - 1) // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    loss_fn = nn.BCEWithLogitsLoss()
    history, best, step, saved = [], float("-inf"), 0, False
    started = time.time()

    for epoch in range(epochs):
        model.train()
        order = list(range(len(train_set)))
        random.shuffle(order)
        for i in range(0, len(order), batch_size):
            batch = [train_set[j] for j in order[i:i + batch_size]]
            enc = tokenizer([e.text for e in batch], padding=True, truncation=True,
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
                eta = spent / step * (total - step)
                print(f"epoch {epoch + 1}/{epochs}  step {step}/{total}  loss {loss.item():.4f}  "
                      f"elapsed {spent / 60:.1f} min  left ~{eta / 60:.1f} min", flush=True)
            if max_steps and step >= max_steps:
                break
        print(f"epoch {epoch + 1}: scoring the dev split and tuning thresholds...", flush=True)
        probs = predict_proba(model, tokenizer, [e.text for e in dev_set], device=device)
        thresholds = tune_thresholds(probs, dev_set)
        dev = metrics([decide(p, EMOTIONS, thresholds) for p in probs], dev_set)
        dev_per_label = dev.pop("per_label")
        history.append({"epoch": epoch + 1, "step": step, "train_loss_last": round(loss.item(), 4), "dev": dev})
        print(f"epoch {epoch + 1}: dev macro-F1 {dev['macro_f1']}  micro-F1 {dev['micro_f1']}  "
              f"(best so far {max(best, dev['macro_f1'])})", flush=True)
        if out_dir is not None and (dev["macro_f1"] > best or not saved):
            best, saved = max(best, dev["macro_f1"]), True
            model.thresholds = thresholds
            model.save(out_dir, tokenizer, extra={"trained_on": "GoEmotions train", "selected_on": "GoEmotions dev",
                                                  "thresholds_tuned_on": "GoEmotions dev", "epoch": epoch + 1,
                                                  "dev": dev, "dev_per_label": dev_per_label, "seed": seed, "lr": lr, "batch_size": batch_size,
                                                  "torch": torch.__version__})
        if max_steps and step >= max_steps:
            break

    report = {"history": history, "best_dev_macro_f1": None if best == float("-inf") else best,
              "train_size": len(train_set), "dev_size": len(dev_set), "seconds": round(time.time() - started, 1)}
    if out_dir is not None:
        (Path(out_dir) / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=64)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early; for a quick test run")
    ap.add_argument("--out", type=Path, default=CHECKPOINTS_DIR / f"emotions-{date.today().isoformat()}")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"training on {device} with {torch.get_num_threads()} CPU threads", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = EmotionClassifier.from_pretrained_encoder(args.encoder, args.max_length)
    report = train(model, tokenizer, load_goemotions("train"), load_goemotions("dev"), epochs=args.epochs,
                   lr=args.lr, batch_size=args.batch_size, seed=args.seed, device=device, out_dir=args.out,
                   max_steps=args.max_steps)
    print(json.dumps({"out": str(args.out), "best_dev_macro_f1": report["best_dev_macro_f1"]}, indent=2))


if __name__ == "__main__":
    main()
