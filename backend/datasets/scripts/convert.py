"""Convert downloaded raw datasets into clean CSV files. No values are created or altered,
only reshaped (joins, splitting columns, mapping label ids to their names).

Usage: python convert.py <raw_dir> <datasets_dir>   (writes mood/, emotions/, topics/, patterns/, eval_set/)
The Kaggle files (Annotated_data.csv, Therapist_responses.csv, Psych_data.csv) and the NRC lexicon are
downloaded by hand into patterns/ and lexicons/nrc-vad/."""
import csv, json, shutil, sys
from pathlib import Path
import pandas as pd

RAW = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
report = {}


def out(folder: str, name: str) -> Path:
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    return d / name


# EmoBank: join text + split with writer / reader aggregated ratings
eb = RAW / "JULIELab_EmoBank/corpus"
base = pd.read_csv(eb / "emobank.csv")
base.to_csv(out("mood", "emobank.csv"), index=False)
report["emobank.csv"] = len(base)
for persp in ("writer", "reader"):
    r = pd.read_csv(eb / f"{persp}.csv")
    m = base[["id", "split", "text"]].merge(r, on="id", how="inner")
    m.to_csv(out("mood", f"emobank_{persp}.csv"), index=False)
    report[f"emobank_{persp}.csv"] = len(m)

# GoEmotions: tsv (no header) -> csv with label names
ge = RAW / "goemotions"
names = (ge / "emotions.txt").read_text().split()
names = names + ["neutral"] if "neutral" not in names else names
for split in ("train", "dev", "test"):
    df = pd.read_csv(ge / f"{split}.tsv", sep="\t", header=None, names=["text", "label_ids", "id"],
                     quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    df["labels"] = df["label_ids"].map(lambda s: ",".join(names[int(i)] for i in s.split(",")))
    df[["id", "text", "label_ids", "labels"]].to_csv(out("emotions", f"goemotions_{split}.csv"), index=False)
    report[f"goemotions_{split}.csv"] = len(df)

# Lemotif: already CSV, copied unchanged
src = RAW / "xaliceli_lemotif/assets/data/lemotif-data-cleaned-flat.csv"
shutil.copy(src, out("topics", "lemotif.csv"))
report["lemotif.csv"] = len(pd.read_csv(src))

# Thinking Trap (Sharma et al. 2023): jsonl prompt/completion -> thought,label
rows = []
for line in (RAW / "behavioral-data_Cognitive-Reframing/data/thinking_traps.jsonl").read_text().splitlines():
    if line.strip():
        o = json.loads(line)
        rows.append({"thought": o["prompt"].removesuffix("->").strip(), "thinking_trap": o["completion"].strip()})
pd.DataFrame(rows).to_csv(out("patterns", "thinking_traps.csv"), index=False)
report["thinking_traps.csv"] = len(rows)

src = RAW / "behavioral-data_Cognitive-Reframing/data/reframing_dataset.csv"
shutil.copy(src, out("patterns", "cognitive_reframing.csv"))
report["cognitive_reframing.csv"] = len(pd.read_csv(src))

# Real World Worry Dataset: cleaned full file, copied unchanged
src = RAW / "ben-aaron188_covid19worry/data_phase_1/files_clean/meta/rwwd_full.csv"
shutil.copy(src, out("eval_set", "real_world_worry.csv"))
report["real_world_worry.csv"] = len(pd.read_csv(src))

for k, v in report.items():
    print(f"{k}\t{v}")
