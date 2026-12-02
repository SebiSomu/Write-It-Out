"""Mood model: a pretrained text encoder with a small head that predicts valence and arousal.

Predictions are squashed into 1-5, the scale of EmoBank and of the evaluation set.
"""
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, PretrainedConfig

DEFAULT_ENCODER = "distilroberta-base"  # Apache-2.0, 82M parameters; small enough for local inference
LOW, HIGH = 1.0, 5.0


class MoodRegressor(nn.Module):
    def __init__(self, encoder: nn.Module, max_length: int = 128, encoder_name: str = DEFAULT_ENCODER):
        super().__init__()
        self.encoder = encoder
        self.max_length = max_length
        self.encoder_name = encoder_name
        hidden = encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 2))

    @classmethod
    def from_pretrained_encoder(cls, name: str = DEFAULT_ENCODER, max_length: int = 128) -> "MoodRegressor":
        return cls(AutoModel.from_pretrained(name), max_length, name)

    @classmethod
    def from_config(cls, config: PretrainedConfig, max_length: int = 128) -> "MoodRegressor":
        """Randomly initialised encoder. Only for tests; it knows nothing about language."""
        return cls(AutoModel.from_config(config), max_length, "random-init")

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)  # mean over real tokens
        return LOW + (HIGH - LOW) * torch.sigmoid(self.head(pooled))  # [batch, 2] = (valence, arousal)

    def save(self, out_dir: Path, tokenizer, extra: dict | None = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(out_dir / "encoder")
        tokenizer.save_pretrained(out_dir / "encoder")
        torch.save(self.head.state_dict(), out_dir / "head.pt")
        meta = {"encoder": self.encoder_name, "max_length": self.max_length, "outputs": ["valence", "arousal"],
                "scale": [LOW, HIGH], **(extra or {})}
        (out_dir / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, model_dir: Path, device: str = "cpu") -> tuple["MoodRegressor", object, dict]:
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        encoder = AutoModel.from_pretrained(model_dir / "encoder")
        model = cls(encoder, meta["max_length"], meta["encoder"])
        model.head.load_state_dict(torch.load(model_dir / "head.pt", map_location=device))
        tokenizer = AutoTokenizer.from_pretrained(model_dir / "encoder")
        return model.to(device).eval(), tokenizer, meta


@torch.no_grad()
def predict(model: MoodRegressor, tokenizer, texts: list[str], batch_size: int = 32, device: str = "cpu") -> list[tuple[float, float]]:
    model.eval()
    out: list[tuple[float, float]] = []
    for i in range(0, len(texts), batch_size):
        batch = tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                          max_length=model.max_length, return_tensors="pt").to(device)
        preds = model(batch["input_ids"], batch["attention_mask"]).cpu().tolist()
        out.extend((p[0], p[1]) for p in preds)
    return out
