# writeitout_ml

The models behind Write It Out: **mood (F3)**, valence and arousal for every sentence on a 1–5 scale; **emotion categories (F5)**, the 27 GoEmotions emotions + neutral per sentence; and **topics (F8)**, Lemotif's 11 everyday topics per entry.

## Layout

| File | What it does |
|---|---|
| `segment.py` | Sentence splitting with character offsets (pysbd, the same splitter that built the eval set). |
| `data.py` | Loads EmoBank **writer** ratings (official train/dev/test) and the 400-sentence eval set. |
| `model.py` | Pretrained encoder (default `distilroberta-base`) + mean pooling + linear head. `MoodRegressor` squashes to 1–5; `EmotionClassifier` gives 28 independent probabilities with per-label thresholds. |
| `train.py` | Mood: fine-tuning on EmoBank train, model selection on dev only. Writes `model.json` and `training.json` next to the weights. |
| `train_emotions.py` | Emotions: fine-tuning on GoEmotions train; per-label thresholds and the best epoch chosen on dev. |
| `evaluate.py` | Mood: Pearson r, MAE and RMSE per dimension; a mean baseline. |
| `emotions_eval.py` | Emotions: macro-F1, micro-F1, exact match, per-label P/R/F1; an always-`neutral` baseline. |
| `topics.py` | Topics: Lemotif loader split, TF-IDF + logistic-regression model, entry windows, pseudo-entry evaluation, `train-tfidf` / `evaluate` commands. |
| `patterns.py` | Thinking patterns (F6): Therapist Q&A + Thinking Trap loaders, label mapping, TF-IDF model, precision thresholds, `train-tfidf` / `evaluate` commands. |
| `needs.py` | Needs (F10, experimental): zero-shot NLI with the BPNSFS questionnaire items as hypotheses; `download` / `try` commands. Nothing is trained. |
| `train_patterns.py` | Thinking patterns: distilroberta multi-label fine-tuning on Q&A sentences; best epoch by dev macro AP. |
| `train_topics.py` | Topics: distilroberta fine-tuning on Lemotif train; best epoch on dev; entry thresholds on dev pseudo-entries. |
| `negation.py` | Negation check: hand-written sentence / negated-sentence pairs; does mood, emotions or needs move the right way? |
| `inference.py` | `analyze(text)` runs whichever models are trained: per-sentence mood and emotions with offsets, entry average, first-to-last shift. An untrained model is reported as `null`. |

## Setup

```
cd ml
pip install -e ".[dev]"
python -m pytest            # offline, uses a tiny random model
```

## Train

```
python -m writeitout_ml.train --epochs 4        # downloads distilroberta-base from Hugging Face
python -m writeitout_ml.evaluate --model checkpoints/mood-YYYY-MM-DD --on emobank-test
python -m writeitout_ml.evaluate --model checkpoints/mood-YYYY-MM-DD --on eval-set
```

For emotions: `python -m writeitout_ml.train_emotions --epochs 3`, then `python -m writeitout_ml.emotions_eval --model checkpoints/emotions-YYYY-MM-DD --on goemotions-test` (or `--on eval-set`). GoEmotions is about 5× larger than EmoBank, so expect roughly 5× the training time.

A GPU helps; on CPU expect hours rather than minutes. Checkpoints go to `ml/checkpoints/` (git-ignored).

## Results: mood model `mood-2026-12-03`

distilroberta-base, 4 epochs on CPU (about 2.5 h), best dev epoch 3 (dev mean r 0.549).

| Test set | n | Valence r | Valence MAE | Arousal r | Arousal MAE |
|---|---|---|---|---|---|
| EmoBank writer test | 1000 | 0.704 | 0.178 | 0.399 | 0.221 |
| Eval set (labels by Claude, an LLM) | 388 | 0.867 | 0.513 | 0.352 | 0.707 |

- Valence beats the mean baseline (MAE 0.217) and ranks sentences well.
- Arousal MAE equals the mean baseline (0.221): no gain in absolute error, weak ranking signal.
  The app does not show arousal.
- Eval-set MAE is high because of the label-spread issue below; r is the fairer number there.
  The eval-set r is not comparable with EmoBank's (consistent LLM labels, diary-like text).

## Results: emotions model `emotions-2026-12-04`

distilroberta-base, 3 epochs on CPU (6.5 h), best dev epoch 3 (dev macro-F1 0.531). Per-label
thresholds tuned on GoEmotions dev.

| Test set | n | Macro-F1 | Micro-F1 | Exact match |
|---|---|---|---|---|
| GoEmotions test | 5,427 | 0.503 | 0.598 | 0.400 |
| Eval set (labels by Claude, an LLM) | 388 | 0.398 | 0.495 | 0.265 |
| baseline: always `neutral`, GoEmotions test | 5,427 | 0.018 | 0.304 | 0.296 |

For reference, the GoEmotions paper reports macro-F1 0.46 for its BERT model (Demszky et al. 2020,
ACL). The numbers are not strictly comparable (different encoder, our own thresholds), only in range.

Per label the model is uneven. On GoEmotions test: gratitude 0.91 F1, amusement 0.82, love 0.82,
remorse 0.70, admiration 0.70, fear 0.64, joy 0.62; weak are grief 0.00 (6 test examples), relief
0.23, realization 0.24, disappointment 0.31, annoyance 0.37, caring 0.38, excitement 0.39,
nervousness 0.39. On the eval set (small counts per label, LLM labels): joy 0.71, fear 0.62,
nervousness 0.64 (precision 0.90), sadness 0.54 (precision 0.80); disapproval 0/20.

**How the app uses it (F5).** Per the plan, emotions never appear as a verdict; they suggest
feeling words on the "How did that feel?" page (`backend/app/emotions.py`). An emotion may suggest
words only when its **dev** precision is ≥ 0.5 over ≥ 20 dev examples (a choice, not fitted; read
from `dev_per_label` in model.json). That admits 13 emotions; their **test** precision, as a check:

| Emotion | dev precision | test precision |
|---|---|---|
| gratitude | 0.949 | 0.932 |
| embarrassment | 0.783 | 0.824 |
| amusement | 0.752 | 0.773 |
| admiration | 0.745 | 0.694 |
| remorse | 0.730 | 0.603 |
| love | 0.728 | 0.759 |
| fear | 0.692 | 0.583 |
| desire | 0.651 | 0.564 |
| optimism | 0.645 | 0.583 |
| sadness | 0.637 | 0.686 |
| joy | 0.546 | 0.586 |
| nervousness | 0.533 | 0.444 |
| surprise | 0.514 | 0.535 |

Dev precision is optimistic (thresholds were tuned on dev); nervousness falls below 0.5 on test.
Left out: anger (0.455 dev), caring, confusion, curiosity, disgust, disapproval, approval,
annoyance, disappointment, excitement, realization, relief, grief, pride (15 dev examples), neutral.
Only labels that cleared their own threshold count (the model's fallback label doesn't), at most 3
emotions per entry, ranked by how many sentences show them. Which words each emotion suggests is
our own mapping onto the F2 word list (`EMOTION_WORDS`). Checkpoints trained before 2026-12-05 need
`python -m writeitout_ml.emotions_eval --model <dir> --save-dev` once to store the dev scores;
`emotions-2026-12-04` already has them.

## Negation check

`negation.py`, pairs in `backend/datasets/eval_set/negation_pairs.csv`: 88 pairs of a sentence and
the same sentence negated, written by Claude (an LLM) on 2026-12-04, not taken from a corpus. 64 have
a mood direction (33 pleasant, 31 unpleasant), 30 an emotion label, 24 a need. Kinds of negation:
not, n't, never, nothing, nobody, none, no, no longer, hardly, double negation ("not unhappy"),
negation outside the clause ("I don't think it went well"), far from, not exactly, without, and
long sentences. The expected direction is mechanical (negating a pleasant sentence should lower
valence), but the pairs are one writer's sentences and easier than real entries.

```
python -m writeitout_ml.negation            # every trained model; --only mood needs; --json out.json
```

Results (2026-12-04):

| Model | Moved the right way | Mean shift |
|---|---|---|
| mood `mood-2026-12-03` (valence) | 64/64 | +1.08 on 1–5 |
| needs `needs-nli` (two_way), target label | 24/24 | +0.81 |
| emotions `emotions-2026-12-04`, named label | 30/30 | +0.49 (drop in that label's probability); chosen for 29 affirmed sentences, no longer chosen for 20 of them when negated |

- **Mood: right direction, but negated unpleasant sentences stop short of neutral.** By the app's
  own wording rule (within 0.2 of 3.0 is "about neutral"), the 31 negated unpleasant sentences read:
  about neutral 23, unpleasant 6, pleasant 2 (mean 2.92). Still unpleasant: "I'm not sad about the
  move" 2.63, "I wasn't angry at my brother" 2.66, "I no longer feel guilty about it" 2.65, "I don't
  think she's angry with me" 2.46, "I wasn't unable to focus at all" 2.41, "I didn't cry after the
  phone call" 2.28. Short forms do the same: "I'm not angry." 2.75 against "I'm angry." 1.51, and
  "I'm not upset with her anymore." 2.54. A resolved feeling still reads a little unpleasant, which
  matters where 3.0 is a cut-off (stuck loops use valence < 3.0).
- Negated pleasant sentences mostly read unpleasant (30 of 33, mean 2.49), as expected. One clear
  miss of landing: "I can't honestly say I enjoyed it." reads pleasant (3.66), though lower than the
  affirmed 4.03.
- **Needs: negating one pole pushes the other pole over 0.9.** The target label fell below 0.9 in 23
  of the 24 pairs that reached it. But with `two_way` scoring, the opposite label of the same need
  reached ≥ 0.9 in 22 of 24 negated sentences: "I wasn't forced to stay late at work again." gives
  autonomy_satisfied 0.94, "Nobody ignored me at the party." relatedness_satisfied 0.99. Some of
  these are right ("My friends don't really care about me." → relatedness_frustrated 1.00), some
  overreach. Dropping neutral makes the model pick between "entailed" and "contradicted", so "not X"
  becomes "the opposite of X". With `three_way` it happens in 3 of 24, but then only 7 of 24
  affirmed sentences reach 0.9 (and real entries scored below 0.1, see Needs), so `two_way` stays.
  The writer's "doesn't fit" answers raise that label's threshold; this is why they matter.
- A pass here means no failure was found on easy, explicit pairs. It doesn't show the models handle
  negation in real entries.

### Fixing negated mood (2026-12-05)

**First attempt, rejected.**

`train_negation.py` fine-tunes `mood-2026-12-03` on `datasets/mood/negation_aug.csv` (220 sentences
written by Claude, an LLM; valence targets set by rule, not rated: ended unpleasant feeling 3.5,
denied unpleasant 3.2, denied pleasant 2.6, negation that stays unpleasant 2.2; arousal not trained
on them) mixed with EmoBank train rows. The keep rule was fixed before training: an epoch counts only
if EmoBank dev mean r stays within 0.01 of the base (0.549). No run met it, so no model was saved and
the app still uses `mood-2026-12-03`.

| Run | EmoBank dev valence r / arousal r / mean | Held-out rule sentences, valence MAE |
|---|---|---|
| base `mood-2026-12-03` | 0.678 / 0.421 / 0.549 | 0.368 |
| lr 1e-5, 3,000 EmoBank rows, epoch 1 (of 3) | – / – / 0.538 | 0.118 |
| lr 1e-5, all 8,062 EmoBank rows, epoch 1 | 0.665 / 0.401 / 0.533 | 0.107 |
| lr 5e-6, 3,000 EmoBank rows, epoch 1 (of 2) | 0.664 / 0.414 / 0.539 | 0.138 |
| same, epoch 2 | 0.663 / 0.411 / 0.537 | 0.136 |

The negation shift is easy to learn, but every run cost about 0.014 valence r on EmoBank dev, at the
lower learning rate too, so the rule-set targets pull against EmoBank's human ratings rather than the
loss being plain drift. The held-out rows share their writer and rules with the training rows, so
their gain is optimistic. The EmoBank test split was not used.

**Second attempt, gated: kept (`mood-2026-12-05-neg`).** The fine-tuned model is used only where it
was trained to help: `mood-2026-12-03` still scores every sentence, and a sentence with a negation cue
(`negcue.py`, a word list: not, no, never, nothing, nobody, none, neither, nor, without, hardly,
cannot, n't) takes its valence from the new model; arousal is always the base's. 174 of 999 EmoBank
dev sentences have a cue. Rule fixed before this run: gated EmoBank dev valence r at most 0.01 below
the base (floor 0.668); then EmoBank test valence r ≥ 0.694 and MAE ≤ 0.188. Run: lr 1e-5, 3,000
EmoBank rows, 2 epochs. Epoch 1 passed (gated dev valence r 0.669, ungated 0.668), epoch 2 didn't
(0.667), so epoch 1 is kept. This is a design change made after the first attempt failed; it passed
its own rule by 0.001 on dev.

| Model | EmoBank test valence r / MAE | Arousal r | Eval set valence r |
|---|---|---|---|
| `mood-2026-12-03` | 0.704 / 0.178 | 0.399 | 0.867 |
| `mood-2026-12-05-neg` (gated) | 0.698 / 0.179 | 0.399 | 0.869 |

Negation pairs (also written by Claude, so this is flattered): 64/64 right way, mean shift +1.23
(was +1.08). Negated unpleasant sentences now read pleasant 24, about neutral 6, unpleasant 1 (mean
3.27; before: 2, 23, 6, mean 2.92). Negated pleasant still read unpleasant 31 of 33 (mean 2.52).
Examples: "I don't feel stressed anymore." 3.01 → 3.69; "I'm not angry." 2.75 → 3.24; "I can't stop
worrying." 1.97, "I didn't sleep at all." 2.42 stay unpleasant.

The checkpoint needs `mood-2026-12-03` next to it (model.json `base`). The app picks the newest
`mood-*` folder, so this one is used; to go back, rename `mood-2026-12-05-neg`.

## Using the models in the app

The backend imports this package if it is installed in the backend's environment:

```powershell
cd C:\write-it-out\backend
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ..\ml
```

`GET /api/entries/{id}/analysis` then runs the newest `checkpoints/<kind>-*` models (or
`WIO_MOOD_MODEL` / `WIO_EMOTIONS_MODEL`). Results are cached in the encrypted journal and
recomputed when the entry text or the model changes. Without the package or a checkpoint the
endpoint returns `available: false` with the reason, and the entry page shows that reason.

The entry page draws valence per sentence on a fixed 2.0–4.0 band (EmoBank train 1st–99th
percentile) with no numbers, and calls a change only when the first and last thirds differ by
at least 0.2 (about the dev valence MAE).

## Topics (F8)

Data: Lemotif (MIT), 1,471 sub-entries with exactly one of 11 topics each (2 rows with none are
dropped). No official split, so a fixed hash split: 1,043 train, 214 dev, 214 test. Rows carry no
writer or entry id, so sub-entries by the same writer can land in different splits. "school"
has 15 / 2 / 2 examples; its scores mean little.

Entries can be about several topics, so the app classifies 2-sentence windows and keeps every
topic whose best window clears that topic's threshold. Checked on **pseudo-entries**: test
sub-entries joined 3 at a time (Lemotif's own entries had up to 3 sub-entries). Thresholds are
tuned on dev pseudo-entries. When both a TF-IDF and an encoder checkpoint exist, the app uses
the one with the higher dev pseudo-entry macro-F1 (`WIO_TOPICS_MODEL` overrides).

```
python -m writeitout_ml.topics train-tfidf                       # ~15 s
python -m writeitout_ml.train_topics                             # encoder, minutes on CPU
python -m writeitout_ml.topics evaluate --model majority --on lemotif-test
python -m writeitout_ml.topics evaluate --model checkpoints/topics-YYYY-MM-DD --on lemotif-entries
```

| Model | Sub-entry accuracy | Sub-entry macro-F1 | Pseudo-entry macro-F1 |
|---|---|---|---|
| Always the most frequent topic | 0.173 | 0.027 | 0.050 |
| TF-IDF + logistic regression | 0.668 | 0.583 | 0.632 |
| distilroberta (5 epochs on CPU, 47 min, best dev epoch 4: dev macro-F1 0.859) | 0.818 | 0.796 | 0.771* |

Test sets are small (214 sub-entries, 71 pseudo-entries), so differences of a few points are noise.

Sentence splitting changed on 2026-12-04 (`segment.py`: split before "I" after ordinary words such as
"me"). It changes the windows of 3 of 71 test pseudo-entries; sub-entry scores don't use windows.
TF-IDF pseudo-entry macro-F1 moved from 0.630 to 0.632 (re-tuned thresholds give the same).
*distilroberta's 0.771 is from the old splitting; re-evaluate with `topics evaluate --model
checkpoints/topics-2026-12-03 --on lemotif-entries`.
Weak topics for TF-IDF: love (0.32), recreation (0.36), school (2 test examples).
Weak topics for distilroberta (pseudo-entry F1): school (0.57, but only 2 examples), recreation (0.57),
love (0.58), friends (0.67, recall 0.58). Strongest: sleep, work, food. Exact topic-set match on
pseudo-entries is 0.38, so a full set is often missed by one topic. With TF-IDF, on a few
real-style entries it missed "faith" in a church entry and "school" in an exam entry.

## Thinking patterns (F6, experimental)

`patterns.py`, `train_patterns.py`. Ten Burns-style patterns per sentence.

- **Train / dev / in-dataset test:** Therapist Q&A annotated by Shreevastava & Foltz (2021),
  `backend/datasets/patterns/Annotated_data.csv` (2,530 patient questions). Sentences inside the part the
  annotators marked get the question's dominant (+ secondary) pattern; all other sentences count as
  "no pattern". Split 70/15/15 by question id: 16,320 / 3,155 / 3,609 sentences, about 1 in 9 marked.
  10 questions whose marked part couldn't be matched to sentences are left out. (With plain pysbd,
  before 2026-12-04: 16,045 / 3,082 / 3,551 and 14 left out; see `segment.py`.)
- **Cross-dataset test:** Thinking Trap (Sharma et al. 2023), 908 thoughts after mapping its labels onto
  the 10 patterns (`THINKING_TRAP_MAP`). Never used for training or tuning.
- **Shown in the app** only above a per-pattern threshold tuned on dev for precision ≥ 0.8 (with ≥ 5
  dev hits). A pattern that never gets there is switched off.

```
python -m writeitout_ml.patterns train-tfidf                # seconds
python -m writeitout_ml.train_patterns                      # encoder, ~1–2 h on CPU
python -m writeitout_ml.patterns evaluate --model checkpoints/patterns-YYYY-MM-DD --on tqa-test
python -m writeitout_ml.patterns evaluate --model checkpoints/patterns-YYYY-MM-DD --on tqa-questions
python -m writeitout_ml.patterns evaluate --model checkpoints/patterns-YYYY-MM-DD --on thinking-trap
```

Threshold-free scores. Detection AP ranks sentences by "any pattern" (compare with the base rate);
type top-1 is, among truly distorted units, how often the highest-scoring pattern is a gold one
(chance 0.10); macro AP averages per-pattern average precision.

| Test set | Model | Detection AP (base rate) | Type top-1 | Macro AP |
|---|---|---|---|---|
| Q&A sentences (in-dataset) | most frequent pattern | 0.122 (0.111) | 0.261 | 0.019 |
| | TF-IDF + logistic regression | 0.216 | 0.281 | 0.058 |
| | distilroberta (`patterns-2026-12-04`)* | 0.266 (0.110) | 0.394 | 0.084 |
| Q&A whole questions | most frequent pattern | 0.698 (0.643) | 0.179 | 0.099 |
| | TF-IDF | 0.818 | 0.266 | 0.179 |
| | distilroberta* | 0.825 | 0.337 | 0.205 |
| Thinking Trap (cross-dataset) | most frequent pattern | 0.950 (0.913) | 0.194 | 0.168 |
| | TF-IDF | 0.907 | 0.372 | 0.267 |
| | distilroberta* | 0.945 | 0.392 | 0.270 |

Majority and TF-IDF rows use the current splitting. *distilroberta was trained and evaluated with
plain pysbd (before 2026-12-04), on 16,045 / 3,082 / 3,551 sentences; retrain it to compare like
with like. Old TF-IDF numbers, same split as distilroberta: 0.211 / 0.292 / 0.058 (sentences),
0.823 / 0.258 / 0.177 (questions), 0.909 / 0.380 / 0.270 (Thinking Trap).

What this says so far: TF-IDF tells the **type** apart above chance on both datasets (0.37 top-1 on
Thinking Trap against 0.19 for the most frequent pattern), but its **detection** doesn't transfer:
on Thinking Trap it ranks distorted thoughts no better than the base rate. 91% of Thinking Trap
thoughts are distorted, so detection there is a weak test anyway. No pattern reaches 0.8 precision on
dev, so the TF-IDF model shows nothing in the app. Both datasets have low annotator agreement
(Shreevastava & Foltz report it; Sharma et al. 2025 discuss it), so expect modest ceilings.

distilroberta (4 epochs, 153 min on CPU, best dev epoch 4, dev macro AP 0.103, dev scores still
rising at the last epoch; compared here with TF-IDF on the same old split): it is better than TF-IDF at telling the **type** apart in-dataset (top-1
0.394 vs 0.292 on sentences, 0.337 vs 0.258 on questions) and detects above the base rate on Q&A
(0.266 vs 0.110; 0.825 vs 0.643). Across datasets it gains almost nothing: type top-1 0.392 vs 0.380
and macro AP 0.270 vs 0.270, and detection AP 0.945 is below the "most frequent pattern" baseline
(0.950), so it doesn't detect distortion on Thinking Trap beyond what its 91% base rate gives. **No
pattern reaches 0.8 dev precision with at least 5 hits, so all 10 thresholds are off
(`labels_on` 0) and the app shows no patterns.** The reported precision, recall and F1 are 0.0
because nothing is predicted at those thresholds; use the AP columns. Per pattern, the best
cross-dataset AP is labeling (0.505, base rate 0.177), mind reading (0.369, 0.142) and
overgeneralization (0.299, 0.196); the weakest are should (0.116, 0.070) and mental filter (0.140,
0.099).

## Needs (F10, experimental)

`needs.py`. Six labels: autonomy, competence and relatedness, each satisfied or frustrated (SDT
scores the two separately; Chen et al. 2015). **Nothing is trained.** Each sentence is the premise
of a zero-shot NLI model; the hypotheses are the 24 items of the Basic Psychological Need
Satisfaction and Frustration Scale (BPNSFS, Chen et al. 2015), four per label, worded as printed in
Kuźma et al. 2020 (Frontiers in Psychology, CC BY). A label's score is the highest entailment
probability over its items and the entry's sentences; entailment is the softmax over the
contradiction and entailment logits only, as in Hugging Face's multi-label zero-shot pipeline.

Model: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT licence, 0.2B parameters, MNLI 0.903 per
its model card). It needs `sentencepiece` (now in the dependencies).

```
pip install sentencepiece protobuf
python -m writeitout_ml.needs download        # about 0.7 GB, once -> checkpoints/needs-nli/
python -m writeitout_ml.needs try "I had to stay late again. My boss decides everything."
```

**Speed.** The downloaded weights are float16, and the model runs in whatever precision it is
stored in. Float16 arithmetic is fast on some CPUs and very slow on many laptop CPUs. Run once per
computer:

```
python -m writeitout_ml.needs bench     # a few minutes; saves the fastest setting in model.json
```

It times float16 and float32, with and without sorting the sentence/statement pairs by length, on
six sample sentences, and keeps the fastest setting whose scores stay within 0.01 of the float16
run. On the cloud machine used for development float16 was fastest (0.41 s per sentence against
0.88 for float32; largest score change 0.0015, no change at the 0.9 threshold on 60 eval-set
sentences). Restart the backend afterwards.

`try` prints the scores per sentence under both entailment scorings (`two_way`, which drops
neutral as Hugging Face's pipeline does, and `three_way`, which keeps it) and the time taken. The
app uses the one named in `checkpoints/needs-nli/model.json` (`entailment`, default `two_way`).
On a 6-sentence test text `three_way` put every score below 0.1 (the model reads most
sentence/item pairs as neutral) and ranked the right need first in 5 of 6 sentences, against 6 of 6
for `two_way`, so the app uses `two_way`. Cost is 24 NLI passes per sentence, so a
long entry takes noticeably longer to analyse the first time (then it is cached).

**Not evaluated.** There is no public labelled journal data for these needs. The one annotated
corpus found (Alharthi et al. 2017, tweets with need and satisfaction layers, used by Stajner et al.
2021, ACL) is not linked publicly. The app therefore shows a need only at score ≥ 0.9 (a choice) and
lets the writer answer "fits" / "doesn't fit"; after 6 answers on a label (at least 2 of each), that
label's threshold moves to the one that agrees best with the answers (`backend/app/needs.py`).

## Baseline (no training)

Predicting the EmoBank train mean for every sentence:

| Test set | n | Valence MAE | Arousal MAE |
|---|---|---|---|
| EmoBank writer, test | 1,000 | 0.217 | 0.221 |
| Eval set (labels by Claude, an LLM) | 388 | 0.900 | 0.662 |

Pearson r is undefined for a constant prediction, so a trained model has to show r > 0 and lower error than this.

Emotions, predicting `neutral` (GoEmotions' most frequent label) for every sentence:

| Test set | n | Macro-F1 | Micro-F1 | Exact match |
|---|---|---|---|---|
| GoEmotions test | 5,427 | 0.018 | 0.304 | 0.296 |
| Eval set (labels by Claude, an LLM) | 388 | 0.009 | 0.115 | 0.137 |

Macro-F1 is the main metric: it weighs rare emotions (grief, pride, relief) as much as common ones. On the eval set it averages over the 26 labels that occur there (no `embarrassment` or `realization`).

## Known issue: different label spread

EmoBank writer ratings sit close to the middle (train SD: valence 0.34, arousal 0.32). The eval set uses the whole scale
(SD: valence 1.06, arousal 0.82). A model trained on EmoBank will predict values near 3, so its **MAE on the eval set
will look poor even if it ranks sentences well**. Use **Pearson r** as the main metric across datasets, and decide on
rescaling only after seeing trained results (any rescaling must be fitted on training or dev data, never on the eval set).

## Known issue: different label habits (emotions)

On GoEmotions a third of sentences are `neutral` and a sentence has 1.18 labels on average; on the eval set 14% are `neutral`, with 1.43 labels per sentence. The eval set comes from journals about one's own feelings, so this gap is expected, but it means GoEmotions-tuned thresholds may under-label journal text. As with mood, don't tune anything on the eval set.

## Caveats

- The eval set's labels come from Claude (an LLM), not from human annotators. Results on it are a comparison with one
  LLM annotator, and comparing a zero-shot LLM against it later would be circular.
- GoEmotions states no separate data license (the repository is Apache-2.0); keep trained emotion weights private until that's clear.
- Per the plan, emotion labels only help pick between nearby feeling words (F2); the app never shows them as a verdict on their own.
- Facebook VA (the plan's second training set) isn't obtained; training uses EmoBank alone.
