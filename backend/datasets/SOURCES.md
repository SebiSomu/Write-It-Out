# Write It Out: dataset sources

Downloaded 2026-12-02. All values are as published by the original authors. Conversion only reshapes the data: it joins tables, renames columns and maps label ids to names. Script: `scripts/convert.py`. Each file sits in the folder named for what it is used for (see `README.md`).

## Obtained

| File | Rows | Source | Version | License (as stated in the repo) |
|---|---|---|---|---|
| mood/emobank.csv | 10,062 | github.com/JULIELab/EmoBank `corpus/emobank.csv` | commit 248ce2a (2022-12-15) | CC-BY-SA 4.0 |
| mood/emobank_writer.csv | 10,062 | same repo, `writer.csv` joined to text + split | same | CC-BY-SA 4.0 |
| mood/emobank_reader.csv | 10,062 | same repo, `reader.csv` joined to text + split | same | CC-BY-SA 4.0 |
| emotions/goemotions_train/dev/test.csv | 43,410 / 5,426 / 5,427 | github.com/google-research/google-research `goemotions/data/*.tsv` (rater-agreement filtered split) | master branch, fetched 2026-12-02 | Repo is Apache-2.0; no separate dataset license is stated in the GoEmotions README |
| topics/lemotif.csv | 1,473 | github.com/xaliceli/lemotif `assets/data/lemotif-data-cleaned-flat.csv`, copied unchanged | commit a6a63df (2020-09-20) | MIT |
| patterns/thinking_traps.csv | 1,077 | github.com/behavioral-data/Cognitive-Reframing `data/thinking_traps.jsonl` | commit 4c1d4af (2023-09-11) | CC BY-NC-ND 4.0 |
| patterns/cognitive_reframing.csv | 600 | same repo, `data/reframing_dataset.csv`, copied unchanged | same | CC BY-NC-ND 4.0 |
| patterns/Annotated_data.csv | 2,530 | kaggle.com/datasets/sagarikashreevastava/cognitive-distortion-detetction-dataset (Shreevastava & Foltz 2021), downloaded by hand 2026-12-03 | — | not stated in the dataset README; check the Kaggle page |
| patterns/Therapist_responses.csv | — | same Kaggle dataset; patient questions + therapist answers, matched by Id_Number | — | as above |
| patterns/Psych_data.csv | 5,318 | kaggle.com/datasets/arnmaud/therapist-qa, the raw Psych Central Q&A (no distortion labels) | — | unknown |
| eval_set/real_world_worry.csv | 2,491 | github.com/ben-aaron188/covid19worry `data_phase_1/files_clean/meta/rwwd_full.csv`, copied unchanged | commit 7324d50 (2021-11-24) | GPL-3.0 |

## Notes

- **EmoBank:** `emobank.csv` V/A/D values are the weighted average of the reader and writer annotations (corpus README: "Use this file by default"); they differ from the writer-only and reader-only files. For Write It Out, use `emobank_writer.csv`.
- **GoEmotions:** `label_ids` index into `emotions.txt` (27 emotions + neutral). The raw per-rater files (on storage.googleapis.com) were blocked from this workspace.
- **Lemotif:** each row appears to be one sub-entry (the paper describes 500 entries with up to 3 sub-entries each). Columns: `Answer` (text) plus one column per feeling and topic.
- **Thinking Trap:** 698 unique thoughts; some have several labels (one row per label). The 18 label strings are kept exactly as published. They include spelling variants that need merging before training, e.g. "Overgeneralizing" / "Overgeneralization" and "Personalizing" / "Personalization".
- **Therapist Q&A (annotated):** `Distorted part` is the annotators' marked sentences; 1,355 of 1,597 are an exact substring of the question, 1,583 match at sentence level (see ml/writeitout_ml/patterns.py). `README.md` in that folder is the dataset's own README.
- **Real World Worry:** the cleaned file has 2,491 rows; the paper reports 2,500 participants before cleaning.
- **CC BY-NC-ND 4.0** (Cognitive Reframing repo): non-commercial use only, and no redistribution of modified versions.

## Not obtained

| Dataset | Reason |
|---|---|
| C-Journal (Elsharawi & El Bolock 2024) | The paper says the data "will be available on OSF" but gives no address. No public copy was found. |
| Facebook VA (Preoţiuc-Pietro et al. 2016) | The paper points to the myPersonality download page; no official copy was reachable. |
| NRC VAD Lexicon v2 | saifmohammad.com is blocked from this workspace. Download it manually from the author's site. |
| GoEmotions raw per-rater files | storage.googleapis.com returned 403 from this workspace. |
