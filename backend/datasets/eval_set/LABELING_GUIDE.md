# Labeling guide — Write It Out evaluation set (400 sentences)

Two people label the same 400 real sentences **independently** (`labels_A.csv`, `labels_B.csv`; different row order). Do not discuss labels until both files are finished. Sentences come unedited from Lemotif (MTurk journal entries) and Real World Worry (COVID-19 free-text); see `../csv/SOURCES.md`.

Label each sentence **on its own**, as what the *writer* feels or thinks in that sentence (the writer perspective, as in EmoBank's `writer` ratings), not how it makes you feel.

| Column | What to enter |
|---|---|
| `valence` | Integer 1–5. 1 = very negative / unpleasant, 3 = neutral, 5 = very positive / pleasant. (Same 1–5 range as EmoBank.) |
| `arousal` | Integer 1–5. 1 = very calm / low energy, 3 = medium, 5 = very excited / high energy. |
| `emotions` | 0–3 labels from the GoEmotions list, separated by `;`. Leave empty if none. Use `neutral` alone if nothing is expressed. List: admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, neutral. |
| `distortion` | `none` unless the sentence itself clearly shows one of Burns' 10 patterns: all-or-nothing, overgeneralization, mental-filter, disqualifying-positive, jumping-to-conclusions, magnification-minimization, emotional-reasoning, should-statements, labeling, personalization. One label. When unsure, choose `none`. |
| `skip` | Put `x` and leave the rest empty if the sentence cannot be judged alone (fragment, no meaning without the previous sentence). Do not guess. |

Rules
1. Judge only what is written. No guessing about the writer's life or mental state.
2. Distortions will be rare in these sources. That is expected; do not search for them.
3. Use the same scale throughout; take a break every ~100 sentences and note the time.
4. Do not look up model output before finishing.

After both files are complete, run:
`python3 -I ../eval_agreement.py labels_A.csv labels_B.csv`

## Emotion list (for the `emotions` column)

The 27 GoEmotions emotions plus `neutral` (Demszky et al. 2020; same names as `emotions.txt` in the GoEmotions repo). Use these words exactly, lowercase, separated by `;`.

- admiration, amusement, anger, annoyance, approval, caring, confusion
- curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement
- fear, gratitude, grief, joy, love, nervousness, optimism
- pride, realization, relief, remorse, sadness, surprise
- neutral (use alone, only if nothing is expressed)
