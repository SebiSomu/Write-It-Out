"""Fine-tune the mood model on EmoBank writer ratings. Not run yet.

    python -m writeitout_ml.train --encoder distilroberta-base --epochs 4

Model selection uses the dev split only; the test split and the eval set are for
reporting, never for choosing hyperparameters.
"""
import argparse
import json
import random
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .data import Example, load_emobank
from .evaluate import metrics
from .model import DEFAULT_ENCODER, MoodRegressor, predict
from .paths import CHECKPOINTS_DIR


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dev_score(m: dict) -> float:
    """Mean Pearson r over valence and arousal (higher is better)."""
    rs = [m[d]["pearson_r"] for d in ("valence", "arousal")]
    return float("-inf") if None in rs else sum(rs) / 2


def train(model: MoodRegressor, tokenizer, train_set: list[Example], dev_set: list[Example], *,
          epochs: int = 4, lr: float = 2e-5, batch_size: int = 32, warmup: float = 0.06,
          seed: int = 13, device: str = "cpu", out_dir: Path | None = None, max_steps: int | None = None,
          log_every: int = 25) -> dict:
    set_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_epoch = (len(train_set) + batch_size - 1) // batch_size
    total = max_steps or epochs * steps_per_epoch
    sched = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    loss_fn = nn.MSELoss()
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
            target = torch.tensor([[e.valence, e.arousal] for e in batch], device=device)
            loss = loss_fn(model(enc["input_ids"], enc["attention_mask"]), target)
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
        print(f"epoch {epoch + 1}: scoring the dev split...", flush=True)
        dev = metrics(predict(model, tokenizer, [e.text for e in dev_set], device=device), dev_set)
        history.append({"epoch": epoch + 1, "step": step, "train_loss_last": round(loss.item(), 4), "dev": dev})
        print(f"epoch {epoch + 1}: dev valence r {dev['valence']['pearson_r']}  arousal r {dev['arousal']['pearson_r']}  "
              f"mean r {round(dev_score(dev), 3)}  (best so far {round(max(best, dev_score(dev)), 3)})", flush=True)
        if out_dir is not None and (dev_score(dev) > best or not saved):
            best, saved = max(best, dev_score(dev)), True
            model.save(out_dir, tokenizer, extra={"trained_on": "EmoBank writer train", "selected_on": "EmoBank writer dev",
                                                  "epoch": epoch + 1, "dev": dev, "seed": seed, "lr": lr,
                                                  "batch_size": batch_size, "torch": torch.__version__})
        if max_steps and step >= max_steps:
            break

    report = {"history": history, "best_dev_mean_r": None if best == float("-inf") else round(best, 3),
              "train_size": len(train_set), "dev_size": len(dev_set), "seconds": round(time.time() - started, 1)}
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default=DEFAULT_ENCODER)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-steps", type=int, default=None, help="stop early; for a quick test run")
    ap.add_argument("--out", type=Path, default=CHECKPOINTS_DIR / f"mood-{date.today().isoformat()}")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"training on {device} with {torch.get_num_threads()} CPU threads", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.encoder)
    model = MoodRegressor.from_pretrained_encoder(args.encoder, args.max_length)
    report = train(model, tokenizer, load_emobank("train"), load_emobank("dev"), epochs=args.epochs, lr=args.lr,
                   batch_size=args.batch_size, seed=args.seed, device=device, out_dir=args.out,
                   max_steps=args.max_steps)
    print(json.dumps({"out": str(args.out), "best_dev_mean_r": report["best_dev_mean_r"]}, indent=2))


if __name__ == "__main__":
    main()
