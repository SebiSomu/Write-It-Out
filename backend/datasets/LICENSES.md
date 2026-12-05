# Licenses — what each dataset allows (checked 2026-12-02)

Read from each repo's own LICENSE/README (files in `raw/`). This is a factual summary, not legal advice.

| Dataset | License stated by the source | Where stated | What it means for Write It Out |
|---|---|---|---|
| EmoBank | CC-BY-SA 4.0 | README "License" | Use and adapt with attribution. Adaptations you share must carry the same license. Text comes from MASC and SemEval-2007 Task 14 (README); I could not open the MASC site to read its terms, so that layer is **unverified**. |
| GoEmotions | **None stated for the data.** Repo is Apache-2.0; the README has no dataset license. Text is Reddit comments; README warns of bias and problematic content. | README, repo root | Treat as research-use until the authors say otherwise. Ask via the repo issues if the trained model will ever be distributed. |
| Lemotif | MIT | LICENSE | Permissive; keep the copyright notice. |
| How We Feel / Mood Meter word grid (`feelings/how-we-feel-emotions.txt`) | **Not stated.** The Mood Meter is from the Yale Center for Emotional Intelligence (Brackett); the 144-word grid is as shown in the How We Feel app, written down by hand. | — | Fine in this private repo, credited in the README. Ask the Yale team before publishing the list or the app. |
| Cognitive Reframing (Thinking Trap + reframes) | **CC BY-NC-ND 4.0** | LICENSE.md | Non-commercial only. **No sharing of adapted material.** Our `patterns/thinking_traps.csv` is a reshaped copy (jsonl → csv), so don't publish it; publish `scripts/convert.py` + the repo link instead. `patterns/cognitive_reframing.csv` is an unchanged copy (attribution required). |
| Therapist Q&A (annotated + raw) | **Not stated** | Kaggle page | Treat as private research data until the licence is confirmed: don't commit the CSVs or publish derived data. |
| Real World Worry | GPL-3.0 | LICENSE | Copyleft. Fine for private research use. If you distribute the data or derived material, the GPL terms apply. |
| NRC VAD v2 (not obtained) | Non-commercial, research/educational use (project page) | saifmohammad.com/WebPages/nrc-vad.html | Fine for this project if it stays non-commercial; blocks a paid product. |

## What to do now
1. **Public GitHub repo:** don't commit `patterns/thinking_traps.csv`. Commit scripts + `SOURCES.md` + download steps. The other CSVs are OK with their notices; keep this file next to them.
2. **Trained weights:** whether weights trained on CC-BY-SA, NC or GPL data inherit those terms is not settled by these licenses. Keep models private/local until you decide the project is non-commercial, or get advice.
3. **Non-commercial rule:** with CC BY-NC-ND and NRC VAD in the stack, treat Write It Out as non-commercial unless you replace them.
4. **Evaluation set** (`eval_set/`): sentences are copied unedited from Lemotif (MIT) and Real World Worry (GPL-3.0). Keep the file in the private repo.
