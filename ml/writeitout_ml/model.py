"""Encoder models: a pretrained text encoder, mean pooling, and a small linear head.

- MoodRegressor (F3): valence and arousal, squashed into 1-5 (EmoBank's scale).
- EmotionClassifier (F5): 28 independent GoEmotions labels (27 emotions + neutral), with
  one decision threshold per label tuned on the dev split.

Both save to a directory holding encoder/, head.pt and model.json; `load` picks the class
from model.json.
"""
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, PretrainedConfig

DEFAULT_ENCODER = "distilroberta-base"  # Apache-2.0, 82M parameters; small enough for local inference
LOW, HIGH = 1.0, 5.0


class EncoderModel(nn.Module):
    kind = "base"
    n_out = 0

    def __init__(self, encoder: nn.Module, max_length: int = 128, encoder_name: str = DEFAULT_ENCODER):
        super().__init__()
        self.encoder = encoder
        self.max_length = max_length
        self.encoder_name = encoder_name
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(encoder.config.hidden_size, self.n_out))

    @classmethod
    def from_pretrained_encoder(cls, name: str = DEFAULT_ENCODER, max_length: int = 128):
        return cls(AutoModel.from_pretrained(name), max_length, name)

    @classmethod
    def from_config(cls, config: PretrainedConfig, max_length: int = 128):
        """Randomly initialised encoder. Only for tests; it knows nothing about language."""
        return cls(AutoModel.from_config(config), max_length, "random-init")

    def head_output(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)  # mean over real tokens
        return self.head(pooled)

    def meta(self) -> dict:
        return {"kind": self.kind, "encoder": self.encoder_name, "max_length": self.max_length}

    def save(self, out_dir: Path, tokenizer, extra: dict | None = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(out_dir / "encoder")
        tokenizer.save_pretrained(out_dir / "encoder")
        torch.save(self.head.state_dict(), out_dir / "head.pt")
        (out_dir / "model.json").write_text(json.dumps({**self.meta(), **(extra or {})}, indent=2), encoding="utf-8")

    @staticmethod
    def load(model_dir: Path, device: str = "cpu"):
        """Returns (model, tokenizer, meta) for any saved EncoderModel."""
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        cls = {"mood": MoodRegressor, "emotions": EmotionClassifier, "topics": TopicClassifier,
               "patterns": PatternClassifier}[meta.get("kind", "mood")]
        model = cls(AutoModel.from_pretrained(model_dir / "encoder"), meta["max_length"], meta["encoder"])
        model.head.load_state_dict(torch.load(model_dir / "head.pt", map_location=device))
        if isinstance(model, EmotionClassifier) and "thresholds" in meta:
            model.thresholds = [float(t) for t in meta["thresholds"]]
        if isinstance(model, PatternClassifier) and "thresholds" in meta:
            model.thresholds = [None if t is None else float(t) for t in meta["thresholds"]]
        tokenizer = AutoTokenizer.from_pretrained(model_dir / "encoder")
        return model.to(device).eval(), tokenizer, meta


class MoodRegressor(EncoderModel):
    kind = "mood"
    n_out = 2

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """[batch, 2] = (valence, arousal) on 1-5."""
        return LOW + (HIGH - LOW) * torch.sigmoid(self.head_output(input_ids, attention_mask))

    def meta(self) -> dict:
        return {**super().meta(), "outputs": ["valence", "arousal"], "scale": [LOW, HIGH]}


class EmotionClassifier(EncoderModel):
    kind = "emotions"

    def __init__(self, encoder: nn.Module, max_length: int = 128, encoder_name: str = DEFAULT_ENCODER):
        from .data import EMOTIONS
        self.labels = list(EMOTIONS)
        self.n_out = len(self.labels)
        super().__init__(encoder, max_length, encoder_name)
        self.thresholds = [0.5] * self.n_out

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """[batch, 28] logits; apply sigmoid for per-label probabilities."""
        return self.head_output(input_ids, attention_mask)

    def meta(self) -> dict:
        return {**super().meta(), "labels": self.labels, "thresholds": [round(t, 3) for t in self.thresholds]}


class TopicClassifier(EncoderModel):
    """F8: one of Lemotif's 11 topics per text (softmax). Entry-level thresholds live in model.json."""
    kind = "topics"

    def __init__(self, encoder: nn.Module, max_length: int = 128, encoder_name: str = DEFAULT_ENCODER):
        from .data import TOPICS
        self.labels = list(TOPICS)
        self.n_out = len(self.labels)
        super().__init__(encoder, max_length, encoder_name)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """[batch, 11] logits; apply softmax for probabilities."""
        return self.head_output(input_ids, attention_mask)

    def meta(self) -> dict:
        return {**super().meta(), "labels": self.labels}


class PatternClassifier(EncoderModel):
    """F6: 10 thinking patterns per sentence, independent sigmoids. Thresholds (tuned on dev for
    precision; None = pattern switched off) live in model.json."""
    kind = "patterns"

    def __init__(self, encoder: nn.Module, max_length: int = 64, encoder_name: str = DEFAULT_ENCODER):
        from .patterns import LABELS
        self.labels = list(LABELS)
        self.n_out = len(self.labels)
        super().__init__(encoder, max_length, encoder_name)
        self.thresholds: list[float | None] = [None] * self.n_out

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.head_output(input_ids, attention_mask)

    def meta(self) -> dict:
        return {**super().meta(), "labels": self.labels, "thresholds": self.thresholds}


# Kept for code written against the first version of this module.
load = EncoderModel.load


def _batches(model: EncoderModel, tokenizer, texts: list[str], batch_size: int, device: str):
    model.eval()
    for i in range(0, len(texts), batch_size):
        yield tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                        max_length=model.max_length, return_tensors="pt").to(device)


@torch.no_grad()
def predict(model: MoodRegressor, tokenizer, texts: list[str], batch_size: int = 32, device: str = "cpu") -> list[tuple[float, float]]:
    """Valence and arousal per text."""
    out: list[tuple[float, float]] = []
    for batch in _batches(model, tokenizer, texts, batch_size, device):
        out.extend((p[0], p[1]) for p in model(batch["input_ids"], batch["attention_mask"]).cpu().tolist())
    return out


@torch.no_grad()
def predict_proba(model: EmotionClassifier, tokenizer, texts: list[str], batch_size: int = 32, device: str = "cpu") -> list[list[float]]:
    """Per-label probabilities (28 per text, in EMOTIONS order)."""
    out: list[list[float]] = []
    for batch in _batches(model, tokenizer, texts, batch_size, device):
        out.extend(torch.sigmoid(model(batch["input_ids"], batch["attention_mask"])).cpu().tolist())
    return out


def decide(probs: list[float], labels: list[str], thresholds: list[float]) -> list[str]:
    """Labels whose probability clears their threshold. If none do, the single most likely label,
    so every sentence gets an answer (the same convention as the GoEmotions data, where every
    example has at least one label)."""
    chosen = [l for l, p, t in zip(labels, probs, thresholds) if p >= t]
    return chosen or [labels[max(range(len(probs)), key=probs.__getitem__)]]


@torch.no_grad()
def predict_softmax(model: TopicClassifier, tokenizer, texts: list[str], batch_size: int = 32, device: str = "cpu") -> list[list[float]]:
    """Topic probabilities per text (11, in TOPICS order, summing to 1)."""
    out: list[list[float]] = []
    for batch in _batches(model, tokenizer, texts, batch_size, device):
        out.extend(torch.softmax(model(batch["input_ids"], batch["attention_mask"]), dim=-1).cpu().tolist())
    return out
