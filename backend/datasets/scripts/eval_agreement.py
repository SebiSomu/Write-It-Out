"""Inter-labeler agreement for the evaluation set. Pure stdlib. Usage: eval_agreement.py A.csv B.csv"""
import csv, sys
from collections import Counter

def load(p):
    return {r["sentence_id"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}

def qwk(a, b, lo=1, hi=5):
    n = hi - lo + 1
    O = [[0]*n for _ in range(n)]
    for x, y in zip(a, b): O[x-lo][y-lo] += 1
    N = len(a); ra = [sum(r) for r in O]; cb = [sum(O[i][j] for i in range(n)) for j in range(n)]
    num = den = 0.0
    for i in range(n):
        for j in range(n):
            w = (i-j)**2 / (n-1)**2
            num += w*O[i][j]; den += w*ra[i]*cb[j]/N
    return 1 - num/den if den else float("nan")

def kappa(a, b):
    N = len(a); po = sum(x == y for x, y in zip(a, b))/N
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k]*cb[k] for k in ca)/N**2
    return (po-pe)/(1-pe) if pe < 1 else float("nan")

A, B = load(sys.argv[1]), load(sys.argv[2])
ids = [i for i in A if i in B and A[i]["valence"] and B[i]["valence"] and not A[i]["skip"] and not B[i]["skip"]]
print(f"labeled by both: {len(ids)} / {len(A)}")
for col in ("valence", "arousal"):
    a = [int(A[i][col]) for i in ids]; b = [int(B[i][col]) for i in ids]
    print(f"{col}: quadratic-weighted kappa = {qwk(a,b):.3f}; exact agreement = {sum(x==y for x,y in zip(a,b))/len(a):.3f}")
da = [A[i]["distortion"].strip() or "none" for i in ids]; db = [B[i]["distortion"].strip() or "none" for i in ids]
print(f"distortion: Cohen's kappa = {kappa(da,db):.3f}; non-'none' by A={sum(x!='none' for x in da)}, by B={sum(x!='none' for x in db)}")
J = []
for i in ids:
    sa = {s.strip() for s in A[i]["emotions"].split(";") if s.strip()}; sb = {s.strip() for s in B[i]["emotions"].split(";") if s.strip()}
    J.append(len(sa & sb)/len(sa | sb) if sa | sb else 1.0)
print(f"emotions: mean Jaccard = {sum(J)/len(J):.3f}")
