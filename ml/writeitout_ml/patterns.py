"""F6 thinking patterns (experimental): Burns-style cognitive distortions per sentence.

Data
- Train, dev, in-dataset test: Therapist Q&A, annotated by Shreevastava & Foltz (2021)
  (`Annotated_data.csv`). Each patient question has a dominant distortion (+ optional secondary)
  and the sentences the annotators marked as distorted. A sentence inside the marked part gets the
  question's label(s); every other sentence counts as "no pattern". Split 70/15/15 by question id
  (hash), so sentences of one question never straddle splits.
- Cross-dataset test: Thinking Trap (Sharma et al. 2023; `thinking_traps.csv` +
  `cognitive_reframing.csv`), short thoughts labelled by mental-health practitioners. Never used
  for training or tuning. This is the experiment that matters: in-dataset scores flatter models.

Labels: the 10 Therapist Q&A distortions, which follow Burns (1999). Thinking Trap labels are
mapped onto them (THINKING_TRAP_MAP); its labels with no counterpart ("negative feeling or
emotion", "comparing and despairing") are dropped, and thoughts left with no label are dropped.

The app shows a pattern only when its probability clears a per-label threshold tuned on dev for
precision >= TARGET_PRECISION. Labels that never reach it are switched off (threshold None).
"""
import argparse
import csv
import hashlib
import json
import pickle
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from .paths import CHECKPOINTS_DIR, DATASETS_DIR

LABELS = ("all_or_nothing", "overgeneralization", "mental_filter", "should", "labeling",
          "personalization", "magnification", "emotional_reasoning", "mind_reading", "fortune_telling")

TQA_MAP = {
    "All-or-nothing thinking": "all_or_nothing", "Overgeneralization": "overgeneralization",
    "Mental filter": "mental_filter", "Should statements": "should", "Labeling": "labeling",
    "Personalization": "personalization", "Magnification": "magnification",
    "Emotional Reasoning": "emotional_reasoning", "Mind Reading": "mind_reading",
    "Fortune-telling": "fortune_telling",
}

# Thinking Trap → the 10 labels above. Keys are lower-cased. None = no distortion; missing = dropped.
THINKING_TRAP_MAP = {
    "all-or-nothing thinking": "all_or_nothing",
    "overgeneralizing": "overgeneralization", "overgeneralization": "overgeneralization",
    # The Therapist Q&A guidelines put "ignoring positives" under mental filter.
    "disqualifying the positive": "mental_filter",
    "should statements": "should",
    "labeling": "labeling",
    # Burns' "personalization and blame"; the Q&A guidelines include blaming others.
    "personalizing": "personalization", "personalization": "personalization", "blaming": "personalization",
    "catastrophizing": "magnification", "magnification": "magnification",
    "emotional reasoning": "emotional_reasoning",
    "mind reading": "mind_reading",
    "fortune telling": "fortune_telling",
    "not distorted": None, "none": None,
}

TARGET_PRECISION = 0.8
MIN_DEV_HITS = 5          # a threshold must select at least this many dev sentences
SPLITS = {"train": (0, 70), "dev": (70, 85), "test": (85, 100)}


@dataclass
class Unit:
    id: str
    group: str            # question id (Q&A) or thought (Thinking Trap)
    text: str
    labels: set[str] = field(default_factory=set)


def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def _bucket(key: str) -> int:
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % 100


def tqa_rows(root: Path | None = None) -> list[dict]:
    with open((root or DATASETS_DIR) / "patterns" / "Annotated_data.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _tqa_labels(r: dict) -> set[str]:
    out = {TQA_MAP[r["Dominant Distortion"]]} if r["Dominant Distortion"] in TQA_MAP else set()
    sec = (r.get("Secondary Distortion (Optional)") or "").strip()
    if sec in TQA_MAP:
        out.add(TQA_MAP[sec])
    return out


def load_tqa(split: str, unit: str = "sentence", root: Path | None = None) -> list[Unit]:
    """unit='sentence': one Unit per sentence (the training/app unit).
    unit='question': one Unit per whole question, for question-level detection."""
    from .segment import sentences
    lo, hi = SPLITS[split]
    out = []
    for r in tqa_rows(root):
        qid = r["Id_Number"]
        if not lo <= _bucket(qid) < hi:
            continue
        labels = _tqa_labels(r)
        if unit == "question":
            out.append(Unit(qid, qid, r["Patient Question"], labels))
            continue
        span = _norm(r["Distorted part"])
        sents = sentences(r["Patient Question"], journal=False)  # as trained; see segment.py
        marked = [s for s in sents if span and (_norm(s.text) in span or (len(s.text) > 20 and span in _norm(s.text)))]
        if span and not marked:
            continue  # marked part couldn't be matched to sentences (14 questions): skip, don't guess
        for k, s in enumerate(sents):
            if len(s.text.split()) < 3:
                continue
            out.append(Unit(f"{qid}:{k}", qid, s.text, labels if s in marked else set()))
    return out


def load_thinking_trap(root: Path | None = None) -> list[Unit]:
    """Both Thinking Trap files, one Unit per distinct thought, labels mapped and merged."""
    root = (root or DATASETS_DIR) / "patterns"
    raw: dict[str, list[str]] = {}
    with open(root / "thinking_traps.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["thought"].strip(), []).append(r["thinking_trap"])
    with open(root / "cognitive_reframing.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            raw.setdefault(r["thought"].strip(), []).extend(r["thinking_traps_addressed"].split(","))
    out = []
    for k, (thought, labels) in enumerate(sorted(raw.items())):
        keys = [l.strip().lower() for l in labels if l.strip()]
        known = [THINKING_TRAP_MAP[l] for l in keys if l in THINKING_TRAP_MAP]
        if not thought or not known:
            continue  # only unmapped labels: no fair gold label
        mapped = {l for l in known if l}
        if mapped and any(l is None for l in known):
            continue  # annotators disagree on whether it's distorted at all
        out.append(Unit(f"tt:{k}", thought, thought, mapped))
    return out


# ---------- metrics ----------

def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def kappa(pred: list[bool], gold: list[bool]) -> float:
    n = len(gold)
    po = sum(p == g for p, g in zip(pred, gold)) / n
    pp, pg = sum(pred) / n, sum(gold) / n
    pe = pp * pg + (1 - pp) * (1 - pg)
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def ranked_ap(scores: list[float], gold: list[bool]) -> float | None:
    """Average precision of a ranking (threshold-free)."""
    pos = sum(gold)
    if not pos:
        return None
    hits, total = 0, 0.0
    for k, (_, g) in enumerate(sorted(zip(scores, gold), key=lambda t: -t[0]), 1):
        if g:
            hits += 1
            total += hits / k
    return total / pos


def metrics(probs: list[list[float]], units: list[Unit], thresholds: list[float | None]) -> dict:
    """Detection (any pattern) and per-pattern scores. With thresholds tuned for precision, recall
    is low by design; AP is reported too because it doesn't depend on a threshold."""
    per, tp_all, fp_all, fn_all = {}, 0, 0, 0
    for j, lab in enumerate(LABELS):
        gold = [lab in u.labels for u in units]
        th = thresholds[j]
        pred = [th is not None and p[j] >= th for p in probs]
        tp = sum(a and b for a, b in zip(pred, gold))
        fp = sum(a and not b for a, b in zip(pred, gold))
        fn = sum(b and not a for a, b in zip(pred, gold))
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
        p, r, f = _prf(tp, fp, fn)
        ap = ranked_ap([q[j] for q in probs], gold)
        per[lab] = {"threshold": th, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
                    "ap": None if ap is None else round(ap, 3), "support": sum(gold), "predicted": sum(pred)}
    any_gold = [bool(u.labels) for u in units]
    any_pred = [any(th is not None and p[j] >= th for j, th in enumerate(thresholds)) for p in probs]
    any_score = [max(p) for p in probs]
    dp, dr, df = _prf(sum(a and b for a, b in zip(any_pred, any_gold)),
                      sum(a and not b for a, b in zip(any_pred, any_gold)),
                      sum(b and not a for a, b in zip(any_pred, any_gold)))
    with_support = [v for v in per.values() if v["support"]]
    # Type among truly distorted units: is the top-scoring pattern one of the gold ones?
    dist = [(p, u) for p, u in zip(probs, units) if u.labels]
    top1 = sum(LABELS[max(range(len(LABELS)), key=p.__getitem__)] in u.labels for p, u in dist) / len(dist) if dist else None
    return {
        "n": len(units), "distorted": sum(any_gold),
        "detection": {"precision": round(dp, 3), "recall": round(dr, 3), "f1": round(df, 3),
                      "kappa": round(kappa(any_pred, any_gold), 3),
                      "ap": None if ranked_ap(any_score, any_gold) is None else round(ranked_ap(any_score, any_gold), 3),
                      "base_rate": round(sum(any_gold) / len(units), 3)},
        "type_top1_accuracy": None if top1 is None else round(top1, 3),
        "type_chance": round(1 / len(LABELS), 3),
        "macro_ap": round(sum(v["ap"] for v in with_support) / len(with_support), 3) if with_support else None,
        "labels_on": sum(t is not None for t in thresholds),
        "per_pattern": per,
    }


def precision_thresholds(probs: list[list[float]], units: list[Unit],
                         target: float = TARGET_PRECISION, min_hits: int = MIN_DEV_HITS) -> list[float | None]:
    """Per pattern, the lowest threshold whose dev precision reaches `target` with at least
    `min_hits` selected sentences. None when no threshold does: the pattern is never shown."""
    out = []
    for j, lab in enumerate(LABELS):
        ranked = sorted(((p[j], lab in u.labels) for p, u in zip(probs, units)), key=lambda t: -t[0])
        best, tp = None, 0
        for k, (score, g) in enumerate(ranked, 1):
            tp += g
            if k < len(ranked) and ranked[k][0] == score:
                continue  # a threshold selects every tied score at once
            if k >= min_hits and tp / k >= target:
                best = score
        out.append(None if best is None else round(float(best), 4))
    return out


# ---------- models ----------

class Majority:
    """Predicts the most frequent training pattern with the training base rate as its score."""
    name = "majority"

    def __init__(self, train: list[Unit]):
        from collections import Counter
        c = Counter(l for u in train for l in u.labels)
        self.scores = [c[l] / len(train) for l in LABELS]
        self.thresholds = [None] * len(LABELS)

    def predict_proba(self, texts):
        return [list(self.scores) for _ in texts]


class TfidfPatterns:
    """TF-IDF word 1–2-grams + one logistic regression per pattern (balanced); C chosen on dev
    by macro average precision."""
    backend = "tfidf"

    def __init__(self, models=None, vectorizer=None, thresholds=None, meta=None):
        self.models, self.vectorizer = models, vectorizer
        self.thresholds = thresholds or [None] * len(LABELS)
        self.meta = meta or {}

    @classmethod
    def fit(cls, train: list[Unit], dev: list[Unit]) -> "TfidfPatterns":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, strip_accents="unicode")
        X = vec.fit_transform([u.text for u in train])
        best = None
        for C in (0.25, 0.5, 1, 2, 5, 10):
            models = []
            for lab in LABELS:
                y = [lab in u.labels for u in train]
                # A pattern with no training example can't be learnt; it always scores 0.
                models.append(LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(X, y)
                              if any(y) else None)
            m = cls(models, vec)
            score = metrics(m.predict_proba([u.text for u in dev]), dev, [None] * len(LABELS))["macro_ap"]
            if best is None or score > best[0]:
                best = (score, C, m)
        score, C, m = best
        m.meta = {"C": C, "dev_macro_ap": score}
        return m

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        X = self.vectorizer.transform(texts)
        cols = [m.predict_proba(X)[:, 1] if m is not None else [0.0] * len(texts) for m in self.models]
        return [[float(c[i]) for c in cols] for i in range(len(texts))]

    def save(self, out_dir: Path, extra: dict | None = None) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "model.pkl", "wb") as f:
            pickle.dump({"models": self.models, "vectorizer": self.vectorizer}, f)
        meta = {"kind": "patterns", "backend": "tfidf", "labels": list(LABELS), "thresholds": self.thresholds,
                "target_precision": TARGET_PRECISION, **self.meta, **(extra or {})}
        (out_dir / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class EncoderPatterns:
    def __init__(self, model, tokenizer, thresholds):
        self.model, self.tokenizer, self.thresholds = model, tokenizer, thresholds

    def predict_proba(self, texts):
        from .model import predict_proba
        return predict_proba(self.model, self.tokenizer, texts)


def load(model_dir: Path):
    """A saved pattern model. Only load checkpoints you made yourself (the TF-IDF one is a pickle)."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    thresholds = meta.get("thresholds") or [None] * len(LABELS)
    if meta.get("backend") == "tfidf":
        with open(model_dir / "model.pkl", "rb") as f:
            d = pickle.load(f)
        return TfidfPatterns(d["models"], d["vectorizer"], thresholds, meta)
    from .model import EncoderModel
    model, tok, _ = EncoderModel.load(model_dir)
    return EncoderPatterns(model, tok, thresholds)


TEST_SETS = {
    "tqa-test": "Therapist Q&A test split (hash 15%), sentences",
    "tqa-questions": "Therapist Q&A test split, whole questions (any sentence flagged = question flagged)",
    "thinking-trap": "Thinking Trap thoughts (Sharma et al. 2023), labels mapped to the 10 patterns; cross-dataset",
}


def evaluate(model, on: str) -> dict:
    if on == "tqa-test":
        units = load_tqa("test")
        probs = model.predict_proba([u.text for u in units])
    elif on == "thinking-trap":
        units = load_thinking_trap()
        probs = model.predict_proba([u.text for u in units])
    elif on == "tqa-questions":
        from .segment import sentences
        units = load_tqa("test", unit="question")
        probs = []
        for u in units:
            sents = [s.text for s in sentences(u.text, journal=False)] or [u.text]
            ps = model.predict_proba(sents)
            probs.append([max(p[j] for p in ps) for j in range(len(LABELS))])
    else:
        raise ValueError(f"unknown test set {on!r}")
    return metrics(probs, units, model.thresholds)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m writeitout_ml.patterns")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-tfidf", help="TF-IDF baseline on Therapist Q&A (seconds)")
    t.add_argument("--out", type=Path, default=None)
    e = sub.add_parser("evaluate")
    e.add_argument("--model", required=True, help="'majority' or a checkpoint directory")
    e.add_argument("--on", required=True, choices=sorted(TEST_SETS))
    args = ap.parse_args()

    if args.cmd == "train-tfidf":
        train, dev = load_tqa("train"), load_tqa("dev")
        m = TfidfPatterns.fit(train, dev)
        m.thresholds = precision_thresholds(m.predict_proba([u.text for u in dev]), dev)
        out = args.out or CHECKPOINTS_DIR / f"patterns-tfidf-{date.today().isoformat()}"
        m.save(out, {"trained_on": "therapist-qa train (Shreevastava & Foltz 2021)",
                     "train_sentences": len(train), "dev_sentences": len(dev)})
        print(json.dumps({"out": str(out), "C": m.meta["C"], "dev_macro_ap": round(m.meta["dev_macro_ap"], 3),
                          "patterns_on": [l for l, th in zip(LABELS, m.thresholds) if th is not None]}, indent=2))
        return

    model = Majority(load_tqa("train")) if args.model == "majority" else load(Path(args.model))
    out = {"model": args.model, "test_set": args.on, "test_set_description": TEST_SETS[args.on],
           "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **evaluate(model, args.on)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
