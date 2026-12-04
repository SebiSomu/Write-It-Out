"""Draw a seeded random sample of real sentences for the Tier-3 evaluation set.

Sources (real, writer-authored text, in the datasets folder):
  - topics/lemotif.csv             column `Answer`      (MIT)
  - eval_set/real_world_worry.csv  column `text_long`   (GPL-3.0)
Nothing is generated or edited. Labels are left EMPTY for human labelers.
Usage: python3 -I make_eval_set.py <datasets_dir> <out_dir>
"""
import csv, random, sys, hashlib
import pysbd

SEED, PER_SOURCE = 20261202, 200
MIN_W, MAX_W = 6, 60
datasets_dir, out_dir = sys.argv[1], sys.argv[2]
seg = pysbd.Segmenter(language="en", clean=False)

def sentences(path, col):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for i, r in enumerate(rows):
        for j, s in enumerate(seg.segment(r[col] or "")):
            s = " ".join(s.split())
            if MIN_W <= len(s.split()) <= MAX_W:
                yield (i, j, s)

pool, seen = [], set()
for src, fn, col in [("lemotif", "topics/lemotif.csv", "Answer"),
                     ("real_world_worry", "eval_set/real_world_worry.csv", "text_long")]:
    cand = []
    for i, j, s in sentences(f"{datasets_dir}/{fn}", col):
        k = s.lower()
        if k in seen: continue
        seen.add(k); cand.append((src, i, j, s))
    random.Random(SEED).shuffle(cand)
    pool += cand[:PER_SOURCE]
    print(src, "candidates", len(cand), "sampled", min(PER_SOURCE, len(cand)))

random.Random(SEED).shuffle(pool)
cols = ["sentence_id", "source", "source_row", "sentence_idx", "text"]
lab = ["valence", "arousal", "emotions", "distortion", "skip"]
rows = []
for n, (src, i, j, s) in enumerate(pool, 1):
    rows.append({"sentence_id": f"E{n:03d}", "source": src, "source_row": i, "sentence_idx": j, "text": s})

def write(path, rs, extra):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols + extra); w.writeheader()
        for r in rs: w.writerow({**r, **{c: "" for c in extra}})

write(f"{out_dir}/eval_master.csv", rows, [])
for name in ("A", "B"):                       # independent shuffled order per labeler
    rs = rows[:]; random.Random(SEED + ord(name)).shuffle(rs)
    write(f"{out_dir}/labels_{name}.csv", rs, lab)
print("total", len(rows), "sha256(master)=", hashlib.sha256(open(f"{out_dir}/eval_master.csv","rb").read()).hexdigest()[:16])
