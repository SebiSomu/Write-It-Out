# Write It Out

A private journal app that reads what you write. You write an entry, press **Done**, name how it felt
in a one-word feeling of your choice, and the app shows how your mood moved through the entry, what
it was about, who was in it, and how this week compares with the weeks before. 
Everything runs and stays on your own computer, in an encrypted database.

It is a reflection tool, not advised to take it as official therapy. The research behind it shows 
modest effects (expressive writing averages r = .075 across 146 randomized studies, Frattaroli 2006), 
so the app makes no health claims, describes rather than interprets, and shows a model's output 
only where that model has been measured to be good enough.

---

## The app

### A look at it

**Writing.** A quiet page with a title and nothing else. It saves as you write, nothing is analysed
while you type, and analysis starts only when you press **Done** (or Ctrl + Enter).

<table>
<tr>
<td width="50%"><img src="readme-pics/Screenshot%202026-12-05%20230215.png" alt="The empty Write page"></td>
<td width="50%"><img src="readme-pics/Screenshot%202026-12-05%20230301.png" alt="An entry being written"></td>
</tr>
</table>

**Naming the feeling.** After you finish, the app asks how it felt: pick the word that fits best
from the 144-word grid, or write your own. It also lists your recent words, and a few words
suggested from the emotions the model found in the entry.

<img src="readme-pics/Screenshot%202026-12-05%20230311.png" alt="'How did that feel?' with the writer's recent words" width="50%">

The grid is 12 × 12, more pleasant to the right and more energy to the top, and each word sits on
its own colour (see [Credits: How We Feel](#credits-how-we-feel)).

<img src="readme-pics/Screenshot%202026-12-05%20230344.png" alt="The 144-word feeling grid" width="100%">

**The models at work.** The entry page shows the feeling you named, the topic the entry is about,
and the **mood trace**: how pleasant each sentence reads, from start to end. Under it, the
experimental **needs** card quotes a sentence, asks whether it reads like a need being met (here
"free to choose" and "capable"), and you answer *Fits* or *Doesn't fit*.

<table>
<tr>
<td width="50%"><img src="readme-pics/Screenshot%202026-12-05%20230408.png" alt="Entry page with the mood trace"></td>
<td width="50%"><img src="readme-pics/Screenshot%202026-12-05%20230426.png" alt="The experimental Needs card"></td>
</tr>
</table>

**Timeline.** How pleasant each finished entry reads, as dots with a line for the average of the
last 5 entries. Point at a dot to see the entry.

<img src="readme-pics/Screenshot%202026-12-05%20230438.png" alt="Timeline of entries" width="60%">

**Does the personal model help?** The Personal model page compares, entry by entry, the average
error of the personal model, the mood model alone, and simply guessing your usual feeling. Each
entry is predicted before the model has seen it, and the chart shows the error by how many feelings
you had named so far. In this screenshot the personal model is never better than the other two: it is clearly
worse at first and about level by 11 feelings. The page is there to show that rather than assume it.

<img src="readme-pics/Screenshot%202026-12-05%20230528.png" alt="Average error of the personal model, the mood model and your usual feeling" width="70%">

**And also:** an entries list, a People and topics page (who and what you write about, and whether
entries mentioning them read differently), a Week summary with one writing prompt, a Feeling words
page for your vocabulary over time, a safety check for entries about self-harm, and Settings for
export, delete, and checking the topic model against your own labels.

### Accounts and privacy

- Several local accounts, each with its **own encrypted journal** (SQLCipher). Your password is
  stretched with Argon2id into the database key; there is no stored password hash and no reset.
- The key lives only in memory while you're logged in. It is dropped when you log out, after 15
  minutes idle, or when the server stops.
- The backend listens on localhost only. No analytics, no cloud calls; the models run on your CPU.
- **Export** all your data as JSON, or **Delete all** from Settings.

### Features

| Page | What you get |
|---|---|
| **Write** | A plain writing page. Nothing is analysed while you type; analysis starts when you press Done. |
| **How did that feel?** | Name the feeling after writing (affect labelling). Modelled on the check-in of the How We Feel app: the 144 feeling words of its Mood Meter grid, 12 × 12, more pleasant to the right and more energy to the top. Each word sits on its own colour, blended across its quadrant as in How We Feel (deep red, yellow, blue or green at the outer corners, pale towards the centre). Arrow keys move around the grid. Or type your own word. Under the map, a few words suggested from the emotions the model found in the entry, each linked to the sentences behind it. |
| **Entry** | Your text with the feeling you named, the topics the entry is about (you can add or remove them), the **mood trace** sentence by sentence (hover a point to see its sentence), people mentioned, and, when they apply, a stuck-loop note and needs. |
| **Entries / Timeline** | All entries, and mood over time with the named feelings. |
| **People & topics** | Who and what you write about, and whether entries that mention them read differently from the rest. Shown only with enough entries on both sides, with corrected significance tests. You can merge names ("Mum" = "mom") or mark a name as not a person. |
| **Week** | This week against the 4 weeks before: mood (group sizes and effect size, no overclaiming), feelings you named, topics, people, word markers, and one writing prompt chosen from the research (expressive writing, third-person retelling, or "what would you tell a friend"). |
| **Feeling words** | Your feeling vocabulary per month: how many feelings you named, how many different words, new words, and how varied they are (entropy). |
| **Personal model** | A small model that learns how your own sense of an entry differs from the mood model's reading, evaluated honestly: each entry is predicted before the model learns from it. |
| **Settings** | Export, delete, and **Check the topic model**: label your own entries blind, then see how well the topic model agrees with you. |

**Safety.** If an entry contains language about self-harm or not wanting to be alive, the app does
not analyse it. It shows a supportive message and a link to [Find A Helpline](https://findahelpline.com).
You can still ask it to analyse the entry anyway. Nothing about this leaves your computer.

**Experimental features**, which say so in the app:

- **Stuck loops.** Notices when you keep coming back to the same thing in entries that read
  unpleasant and contain few cause or planning words, and offers a problem-solving prompt. Never a
  verdict.
- **Needs.** Autonomy, competence and relatedness, each satisfied or frustrated
  (Self-Determination Theory). You answer "fits" / "doesn't fit", and your answers tune when a need
  is shown.
- **Thinking patterns.** Ten Burns-style patterns ("all-or-nothing", "mind reading", …). Shown only
  above 80% precision on dev data. No pattern reaches that yet, so the app currently shows none.

---

## How it's built

```
write-it-out/
├── frontend/   SolidJS + Vite + TypeScript, plain CSS
├── backend/    FastAPI + SQLCipher, one encrypted database per account
│   ├── app/        API and features (one module per feature)
│   ├── datasets/   training and evaluation data, sources, licences
│   └── tests/
└── ml/         writeitout_ml: training, evaluation and inference for every model
    ├── writeitout_ml/
    ├── checkpoints/   trained models (git-ignored)
    └── tests/
```

### Frontend

SolidJS with `@solidjs/router`, TypeScript and Vite; no UI library. Plain CSS design tokens with a
light and a dark theme. Fonts: Newsreader (text) and Instrument Sans (interface). Mood charts are
hand-drawn SVG. The four quadrant colours were checked for contrast and colour-blind separation in
both themes, and colour is never the only cue. The dev server proxies `/api` to the backend.

### Backend

FastAPI. One module per feature in `backend/app/`:

| Module | Feature |
|---|---|
| `vault.py`, `db.py` | accounts, Argon2id key derivation, encrypted storage |
| `analysis.py` | runs the models; caches each model's part separately in the encrypted journal |
| `feelings.py`, `vocabulary.py`, `emotions.py` | feeling words, vocabulary stats, emotion-based suggestions |
| `people.py`, `topic_eval.py` | names (spaCy) with mood comparisons; topic-model check on your own labels |
| `weekly.py`, `markers.py` | weekly reflection; language markers against your own 30-day baseline |
| `personal.py` | ridge model on top of the mood model, prequential evaluation |
| `loops.py`, `needs.py`, `safety.py` | stuck loops, needs thresholds, safety rules |

**Analysis cache.** Each model's result is stored per entry with a hash of the text and the model's
name, so editing an entry or installing a new model recomputes only what changed. Fast models (mood,
emotions, topics, patterns) and the slow one (needs) run under separate locks. A page asks only for
the parts it shows: the feeling page computes only emotions, and the entry page shows everything
else first and adds needs when they're ready. Without the ML package or a checkpoint, analysis
reports itself as unavailable and says why, instead of guessing.

### Statistics in the app

- Comparisons (people, topics) are shown only with at least 5 entries on each side. They use
  permutation tests with Benjamini–Hochberg correction and show effect sizes and group sizes.
- The weekly mood comparison is descriptive (Hedges' g and n). A change is called only above the
  mood model's typical error (0.2 on a 1–5 scale).
- Language markers (I/me vs my, absolutist words, cause and insight words) are counted from
  published word lists, compared only with your own baseline, and never interpreted.

---

## The models

All encoders are `distilroberta-base` (82M parameters, Apache-2.0), fine-tuned on CPU. Every model
was chosen on its dev split only; test splits were used once for reporting. Full numbers, commands
and caveats are in [`ml/README.md`](ml/README.md).

| Model | Data | Result (test) | How the app uses it |
|---|---|---|---|
| **Mood** (valence, arousal per sentence) | EmoBank writer ratings, 10k sentences | valence r 0.704, MAE 0.178 (mean baseline MAE 0.217); arousal r 0.399, no better than baseline MAE | Valence only, on the mood trace. Arousal isn't shown. |
| **Mood, negation fix** | the above + 220 negated sentences | valence r 0.698, MAE 0.179 | Used only for the valence of sentences that contain a negation (see below) |
| **Emotions** (27 GoEmotions labels + neutral) | GoEmotions, 58k Reddit comments | macro-F1 0.503 (paper's BERT: 0.46) | Suggests feeling words only for the 13 emotions with dev precision ≥ 0.5; never shown as a verdict |
| **Topics** (11 Lemotif topics) | Lemotif journal entries | pseudo-entry macro-F1 0.771 (TF-IDF 0.632, majority 0.050) | Topics per entry, from 2-sentence windows |
| **Thinking patterns** (10) | Therapist Q&A; Thinking Trap as cross-dataset test | above baseline in-dataset; across datasets, no better than baseline at detection | Nothing shown: no pattern reaches 0.8 dev precision |
| **Needs** (6) | none: zero-shot NLI (DeBERTa-v3, MIT) with the 24 BPNSFS questionnaire items as hypotheses | not evaluated (no public labelled data) | Shown at score ≥ 0.9; your answers move each threshold |

### How the models work

**One pipeline, one entry point.** `writeitout_ml.inference.analyze(text)` is the only thing the
backend calls. It splits the entry into sentences with character offsets (pysbd, plus a fix for
"me. I"), runs whichever models are installed, and returns per-sentence and per-entry results. A
model that isn't trained is reported as unavailable, never guessed.

```
entry text
   └─ sentence splitter (pysbd + fix, keeps character offsets)
        ├─ mood encoder      → valence per sentence, entry average, start→end shift
        │    └─ negation gate: sentences with a negation word take valence from the tuned copy
        ├─ emotions encoder  → 28 probabilities per sentence → suggested feeling words
        ├─ topics encoder    → 2-sentence windows → best window per topic → entry topics
        ├─ patterns encoder  → 10 probabilities per sentence → shown only above its threshold
        └─ needs NLI model   → entailment of 24 questionnaire statements → 6 need scores
   └─ cached per entry and per model in the encrypted journal, then served by the API
```

**The encoder.** Mood, emotions, topics and patterns share one design: a pretrained transformer
encoder with a small head on top (`ml/writeitout_ml/model.py`). The encoder is `distilroberta-base`
from Hugging Face `transformers`: a RoBERTa model distilled to 6 transformer layers, 768 hidden
units, 12 attention heads and a 50,265-token byte-pair vocabulary (82M parameters, Apache-2.0). It
was chosen because it is small enough to run on a laptop CPU.

1. The tokenizer turns a sentence into token ids (at most 128; 64 for patterns).
2. Self-attention layers turn those into one contextual vector per token.
3. **Mean pooling** averages the vectors of the real tokens (padding is masked out) into one
   768-number sentence vector.
4. A dropout (0.1) and a single linear layer map that vector to the model's outputs.

The **whole network is fine-tuned**, encoder included, not just the head. Training uses PyTorch with
AdamW (weight decay 0.01), a linear warm-up then linear decay of the learning rate, gradient
clipping at 1.0, and a fixed seed (13). All training ran on CPU. The head and the loss are what
differ per task:

| Model | Head → output | Loss | Settings | Training time (CPU) | What is chosen on the dev split |
|---|---|---|---|---|---|
| Mood | 2 outputs → sigmoid scaled to 1–5 (valence, arousal) | mean squared error | lr 2e-5, batch 32, 4 epochs | 2.5 h | epoch (best mean Pearson r of the two) |
| Emotions | 28 outputs → independent sigmoids (multi-label) | binary cross-entropy | lr 3e-5, batch 32, 3 epochs | 6.5 h | epoch and **one probability threshold per emotion** |
| Topics | 11 outputs → softmax (one topic per text) | cross-entropy | lr 3e-5, batch 16, 5 epochs | 47 min | epoch and one threshold per topic on pseudo-entries |
| Patterns | 10 outputs → independent sigmoids | binary cross-entropy | lr 3e-5, batch 32, 4 epochs | 2.5 h | epoch (dev macro AP) and a per-pattern threshold that gives ≥ 80% precision, or "off" |

A few design points that follow from this:

- **Why independent sigmoids for emotions and patterns.** A sentence can carry several emotions or
  patterns at once, so each label gets its own yes/no probability and its own threshold, instead of
  competing in a softmax. If no label clears its threshold, the most likely one is returned so a
  sentence always gets an answer; the app then uses only the labels that really cleared theirs.
- **Why a sigmoid scaled to 1–5 for mood.** It keeps predictions inside EmoBank's rating range, so
  the mood model can't output impossible values.
- **Topics on windows.** Entries are about several things, but the topic model was trained on short
  texts with one topic each. So an entry is cut into overlapping 2-sentence windows, each window is
  classified, and an entry gets every topic whose best window beats that topic's threshold.
- **Thresholds are tuned, not defaulted.** The decision thresholds and the "show only above 80%
  precision" rule come from the dev split. Test splits are scored once, afterwards.
- **A simpler model for comparison.** Topics and patterns also have a TF-IDF baseline (word and
  two-word counts, then logistic regression with balanced class weights). The app uses whichever
  scores higher on dev, so the transformer has to earn its place.
- **Mood negation gate.** The negation-tuned mood model is a second checkpoint whose `model.json`
  names its base. At inference the base scores every sentence, and a regular expression finds
  sentences with a negation word; only those take their valence from the tuned model.

**Needs: no training, a different kind of transformer.** The needs feature uses a DeBERTa-v3
natural-language-inference model (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, MIT). An NLI model
reads a *premise* and a *hypothesis* and says whether the first entails or contradicts the second.
Here each sentence of your entry is the premise, and the hypotheses are the 24 statements of the
Basic Psychological Need Satisfaction and Frustration Scale ("I feel that my decisions reflect what I
really want"). The probability of entailment, over the contradiction/entailment pair only, is
the score, and a need's score is its best statement over all sentences. That is 24 model passes per
sentence, which is why needs run separately and last, with their own lock. Weights are stored in
float16, which is about 9× slower than float32 on many laptop CPUs, so `needs bench` times both and
saves the faster one.

**Non-neural parts.** Several features use no trained model, on purpose, where there's no labelled
data to train one:

- **Safety:** hand-written phrase rules, tuned for recall.
- **Stuck loops:** TF-IDF cosine similarity between your own entries, a relative similarity cut, and
  word lists for cause and planning words.
- **Language markers:** word counts from published lists, as a z-score against your own 30 days.
- **People:** spaCy's `en_core_web_md` named-entity recogniser plus family words, then permutation
  tests (5,000 shuffles) with Benjamini–Hochberg correction.
- **Personal model:** a ridge regression (penalty 1, features standardised) on three numbers from
  the mood model (entry valence, entry arousal, lowest sentence valence), trained to predict the
  valence of the feeling word you named. It starts predicting after 5 labels and is scored
  *prequentially*: each entry is predicted before the model sees its label, and the gain over the
  mood model alone gets a bootstrap 95% interval.

**How models are checked.** Selection uses only a dev split. Test splits are for reporting.
Evaluation goes in tiers: public benchmarks (EmoBank, GoEmotions, Lemotif test), then a 400-sentence
journal-style set, then your own labelling in the app (topics), then a per-user check (personal
model). Every model is compared with a trivial baseline (the mean, or the most frequent label), and
cross-dataset tests (patterns on Thinking Trap) check whether a result carries over to other data.

### What else was done

- **Sentence splitting.** pysbd never split before "I" after words like "me" or "ok" ("He told me.
  I cried." stayed one sentence). This was fixed in `segment.py`, and training, evaluation and the
  app all split the same way.
- **Evaluation set.** 400 journal-style sentences from Lemotif and Real World Worry, labelled for
  mood and emotions. The labels are by an LLM (Claude), not people, and are reported that way.
- **Negation test.** 88 pairs of a sentence and its negation ("I'm angry." / "I'm not angry.").
  Every model moved the right way. But negated bad feelings landed at or below neutral.
- **Negation fix for mood.** Fine-tuning the whole model on 220 negated sentences (written by
  Claude, scored by four rules) cost EmoBank accuracy and was rejected by a rule set before
  training. What was kept is a **gated** version: the original model scores every sentence, and
  only sentences with a negation word take their valence from the fine-tuned model. Example: "I
  don't feel stressed anymore." went from 3.01 to 3.69, while "I can't stop worrying." stays
  unpleasant at 1.97. Every run, including the rejected ones, is in `ml/README.md`.
- **Emotions → feeling words.** Each emotion's dev precision is stored with the checkpoint. Only
  labels that clear their own threshold count, and at most 3 suggestions are shown.
- **Speed.** Per-part caching, and a `needs bench` command that picks float16 or float32 per
  computer. Stored float16 weights were about 9× slower on a laptop CPU.
- **Topic check on real entries.** Blind labelling in the app, then per-topic precision, recall
  and F1, macro-F1 with a bootstrap 95% interval, and a list of disagreements.
- **Personal model.** Ridge regression from the mood model's outputs to the valence of the feeling
  you named (its grid column; NRC VAD for your own words). Evaluated prequentially against the base model.

### Known limits

- The mood model reads wording, not the story ("I finally fixed the bug I struggled with for ages"
  can dip because of "struggled"). Its scale is compressed toward neutral, like EmoBank's ratings.
- Negation is detected from a word list ("That worry is gone now" has none).
- Anger isn't suggested as a feeling word (dev precision 0.455).
- Safety detection is hand-written phrase rules. High recall was the goal, but recall hasn't been
  measured on labelled data.
- Needs, stuck loops and the personal model have no public labelled data to test them on.
- The negation training sentences and test pairs were written by the same LLM, so the negation
  scores are optimistic.

---

## Running it

Windows, PowerShell. Python 3.10+ and Node 18+.

**Backend**

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# models (optional; without them the app runs and says analysis is unavailable)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ..\ml
# names on the People page (optional)
pip install spacy
python -m spacy download en_core_web_md
uvicorn app.main:app --port 8000
```

**Frontend**

```powershell
cd frontend
npm install
npm run dev        # http://localhost:3000
```

**Models.** Checkpoints aren't in the repo. Training commands, times and evaluation are in
[`ml/README.md`](ml/README.md). The app uses the newest `ml/checkpoints/<kind>-*` folder of each
kind.

**Feeling words.** The grid is `backend/datasets/feelings/how-we-feel-emotions.txt`, one line per word:
`word, pleasantness, energy`, both 1–12. Words you type yourself get a position from the NRC VAD Lexicon
v2 (non-commercial licence) if you download it into `backend/datasets/lexicons/nrc-vad/`; otherwise
they have none. Without the grid file the app falls back to its older list of about 100 words.

**Tests**

```powershell
cd backend; pytest            # 107 tests
cd ..\ml; pytest              # 38 tests
cd ..\frontend; npm run build # type check + build
```

---

## Data and licences

Sources, papers and licences for every dataset are in [`backend/datasets/`](backend/datasets)
(`SOURCES.md`, `LICENSES.md`). Some data is non-commercial (Cognitive Reframing / Thinking Trap:
CC BY-NC-ND; NRC VAD), some is copyleft (EmoBank: CC-BY-SA; Real World Worry: GPL-3.0), and the
Therapist Q&A licence is unconfirmed. So **treat Write It Out and its trained models as
non-commercial**. Licence-restricted files are git-ignored and downloaded by hand.

### Credits: How We Feel

The way you name a feeling after writing is modelled on the emotion check-in of
[How We Feel](https://howwefeel.org), a free app from The How We Feel Project, Inc., created with the
Yale Center for Emotional Intelligence (Marc Brackett and colleagues). Taken from it:

- **The check-in itself:** picking one precise word for how you feel from a grid ordered by
  pleasantness and energy, based on the Mood Meter (Yale Center for Emotional Intelligence), which
  rests on the circumplex model of emotion.
- **The 144 words and where each one sits**, written down by hand from the app into
  `backend/datasets/feelings/how-we-feel-emotions.txt`.
- **The look of the grid:** four colour families (red, yellow, blue, green) with a gradient inside each
  quadrant. The corner colours were picked by eye from screenshots of the app and adjusted so dark
  text passes 4.5:1 contrast (`frontend/src/lib/feelingColors.ts`).

Write It Out is not affiliated with How We Feel or Yale. The word list and grid are used in a private,
non-commercial project; check with them before publishing the list or the app.

The code is MIT-licensed (see `LICENSE`).
