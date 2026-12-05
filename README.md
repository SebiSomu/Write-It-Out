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
| **How did that feel?** | Name the feeling after writing (affect labelling). About 100 everyday feeling words laid out on a mood map in four coloured quadrants (pleasant/unpleasant × high/low energy), or type your own word. Under the map, a few words suggested from the emotions the model found in the entry, each linked to the sentences behind it. |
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
  you named (NRC VAD). Evaluated prequentially against the base model.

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

**Feeling map positions (optional).** Download the NRC VAD Lexicon v2 (non-commercial licence) into
`backend/datasets/lexicons/nrc-vad/`. Without it, feeling words have no position on the map.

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

The code is MIT-licensed (see `LICENSE`).
