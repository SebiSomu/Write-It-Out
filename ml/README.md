# writeitout_ml

The models behind Write It Out. So far only **mood (F3)**: valence and arousal for every sentence, on a 1–5 scale.

## Layout

| File | What it does |
|---|---|
| `segment.py` | Sentence splitting with character offsets (pysbd, the same splitter that built the eval set). |
| `data.py` | Loads EmoBank **writer** ratings (official train/dev/test) and the 400-sentence eval set. |
| `model.py` | `MoodRegressor`: pretrained encoder (default `distilroberta-base`), mean pooling, linear head, output squashed to 1–5. |
| `train.py` | Fine-tuning on EmoBank train, model selection on dev only. Writes `model.json` and `training.json` next to the weights. |
| `evaluate.py` | Pearson r, MAE and RMSE per dimension; a mean baseline. |
| `inference.py` | `analyze(text)` → per-sentence scores with offsets, entry average, first-to-last shift. |

## Setup

```
cd ml
pip install -e ".[dev]"
python -m pytest            # offline, uses a tiny random model
```

## Train (not run yet)

```
python -m writeitout_ml.train --epochs 4        # downloads distilroberta-base from Hugging Face
python -m writeitout_ml.evaluate --model checkpoints/mood-YYYY-MM-DD --on emobank-test
python -m writeitout_ml.evaluate --model checkpoints/mood-YYYY-MM-DD --on eval-set
```

A GPU helps; on CPU expect hours rather than minutes. Checkpoints go to `ml/checkpoints/` (git-ignored).

## Baseline (no training)

Predicting the EmoBank train mean for every sentence:

| Test set | n | Valence MAE | Arousal MAE |
|---|---|---|---|
| EmoBank writer, test | 1,000 | 0.217 | 0.221 |
| Eval set (labels by Claude, an LLM) | 388 | 0.900 | 0.662 |

Pearson r is undefined for a constant prediction, so a trained model has to show r > 0 and lower error than this.

## Known issue: different label spread

EmoBank writer ratings sit close to the middle (train SD: valence 0.34, arousal 0.32). The eval set uses the whole scale
(SD: valence 1.06, arousal 0.82). A model trained on EmoBank will predict values near 3, so its **MAE on the eval set
will look poor even if it ranks sentences well**. Use **Pearson r** as the main metric across datasets, and decide on
rescaling only after seeing trained results (any rescaling must be fitted on training or dev data, never on the eval set).

## Caveats

- The eval set's labels come from Claude (an LLM), not from human annotators. Results on it are a comparison with one
  LLM annotator, and comparing a zero-shot LLM against it later would be circular.
- Facebook VA (the plan's second training set) isn't obtained; training uses EmoBank alone.
