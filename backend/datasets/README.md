# Datasets

One folder per purpose. The loaders in `ml/writeitout_ml/data.py` and `patterns.py` and the feeling
lexicon loader in `backend/app/feelings.py` read from these paths. Set `WIO_DATASETS` to point the ML
package at another copy of this folder.

| Folder | Files | Used for |
|---|---|---|
| `mood/` | `emobank_writer.csv` (used), `emobank_reader.csv`, `emobank.csv` | Mood model: valence and arousal training and test |
| `emotions/` | `goemotions_train.csv`, `goemotions_dev.csv`, `goemotions_test.csv` | Emotions model (F5) |
| `topics/` | `lemotif.csv` | Topics model (F8) |
| `patterns/` | `Annotated_data.csv`, `Therapist_responses.csv`, `Psych_data.csv`, `thinking_traps.csv`, `cognitive_reframing.csv`, `README.md` (the Kaggle dataset's own) | Thinking patterns (F6): train/dev/test (Therapist Q&A) and cross-dataset test (Thinking Trap) |
| `feelings/` | `how-we-feel-emotions.txt` | The 144 feeling words (F2) and their grid cells: `word, pleasantness, energy`, 1–12; written down by the writer from the How We Feel app / Mood Meter |
| `lexicons/nrc-vad/` | NRC VAD Lexicon v2.1 | Positions for feeling words the writer types themselves (F2, F11) |
| `eval_set/` | `eval_labels.csv`, `eval_master.csv`, `real_world_worry.csv`, `negation_pairs.csv` | The 388-sentence evaluation set (labels by Claude, an LLM) and the file its sentences were drawn from; 88 sentence / negated-sentence pairs written by Claude for the negation check (`ml/writeitout_ml/negation.py`) |
| `scripts/` | `convert.py`, `make_eval_set.py`, `eval_agreement.py` | Rebuild the CSVs from raw downloads; draw the evaluation set; labeler agreement |

`SOURCES.md` says where every file came from and `LICENSES.md` what each licence allows. Several files
are git-ignored because of their licences or because it is not stated: `patterns/Annotated_data.csv`,
`patterns/Therapist_responses.csv`, `patterns/Psych_data.csv`, `patterns/thinking_traps.csv`,
`patterns/README.md` and `lexicons/`. Download them by hand (steps in `SOURCES.md`).

```
python scripts/convert.py <raw_dir> .                 # writes mood/, emotions/, topics/, patterns/, eval_set/
python -I scripts/make_eval_set.py . <out_dir>        # same sample as eval_set/eval_master.csv
python scripts/eval_agreement.py labels_A.csv labels_B.csv
```
