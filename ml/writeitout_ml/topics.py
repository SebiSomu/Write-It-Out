"""F8 topics: which of Lemotif's 11 topics an entry is about.

Lemotif sub-entries each have exactly one topic, so the models are single-label classifiers
over TOPICS. A journal entry can be about several things, so in the app an entry is split into
short windows (2 sentences, close to Lemotif's median of 29 words), each window is classified,
and the entry gets every topic whose best window clears that topic's threshold.

That entry-level step has no real labelled data. It is checked on pseudo-entries: Lemotif
sub-entries joined three at a time, which is how the paper describes the original entries
(up to 3 sub-entries each). Thresholds are tuned on dev pseudo-entries, reported on test ones.

Models:
- majority: always the most frequent training topic (the floor).
- tfidf:    TF-IDF word 1–2-grams + logistic regression (scikit-learn). Trains in seconds.
- encoder:  distilroberta fine-tuned with a softmax head (train_topics.py).

    python -m writeitout_ml.topics train-tfidf
    python -m writeitout_ml.topics evaluate --model majority --on lemotif-test
    python -m writeitout_ml.topics evaluate --model checkpoints/topics-tfidf-YYYY-MM-DD --on lemotif-entries
"""
import argparse
import json
import pickle
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

from .data import TOPICS, LabeledText, load_lemotif_topics
from .paths import CHECKPOINTS_DIR
from .segment import sentences

WINDOW = 2          # sentences per window
GROUP = 3           # sub-entries per pseudo-entry
GRID = [round(0.05 * i, 2) for i in range(2, 20)]


# ---------- metrics ----------

def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def set_metrics(preds: list[set[str]], gold: list[set[str]]) -> dict:
    """Per-topic P/R/F1 for label sets; macro-F1 over topics present in gold."""
    per, TP, FP, FN = {}, 0, 0, 0
    for t in TOPICS:
        tp = sum(t in p and t in g for p, g in zip(preds, gold))
        fp = sum(t in p and t not in g for p, g in zip(preds, gold))
        fn = sum(t not in p and t in g for p, g in zip(preds, gold))
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        p, r, f = prf(tp, fp, fn)
        per[t] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "support": tp + fn}
    present = [t for t in TOPICS if per[t]["support"]]
    return {
        "n": len(gold),
        "macro_f1": round(sum(per[t]["f1"] for t in present) / len(present), 3),
        "micro_f1": round(prf(TP, FP, FN)[2], 3),
        "exact_match": round(sum(p == g for p, g in zip(preds, gold)) / len(gold), 3),
        "per_topic": per,
    }


def single_metrics(probs: list[list[float]], gold: list[LabeledText]) -> dict:
    """Sub-entry level: the top topic vs. the one gold topic."""
    preds = [{TOPICS[max(range(len(p)), key=p.__getitem__)]} for p in probs]
    m = set_metrics(preds, [set(g.labels) for g in gold])
    m["accuracy"] = m.pop("exact_match")
    return m


# ---------- pseudo-entries and windows ----------

def pseudo_entries(rows: list[LabeledText], group: int = GROUP) -> list[tuple[str, set[str]]]:
    """Consecutive sub-entries (in file order) joined into one text; gold = union of topics."""
    out = []
    for i in range(0, len(rows) - group + 1, group):
        part = rows[i:i + group]
        out.append(("\n".join(r.text for r in part), {l for r in part for l in r.labels}))
    return out


def windows(text: str, size: int = WINDOW, journal: bool = True) -> list[tuple[int, int]]:
    """(start, end) offsets of overlapping windows of `size` sentences (one window if shorter).
    journal=False: pysbd's splitting as used when the thresholds were tuned (see segment.py)."""
    spans = sentences(text, journal=journal)
    if not spans:
        return []
    if len(spans) <= size:
        return [(spans[0].start, spans[-1].end)]
    return [(spans[i].start, spans[i + size - 1].end) for i in range(len(spans) - size + 1)]


def entry_scores(model, text: str, journal: bool = True) -> tuple[list[tuple[int, int]], list[float]]:
    """Windows and, per topic, the best window probability."""
    wins = windows(text, journal=journal)
    if not wins:
        return [], [0.0] * len(TOPICS)
    probs = model.predict_proba([text[s:e] for s, e in wins])
    return wins, [max(p[j] for p in probs) for j in range(len(TOPICS))]


def decide_entry(scores: list[float], thresholds: list[float]) -> set[str]:
    return {t for t, s, th in zip(TOPICS, scores, thresholds) if s >= th}


def tune_entry_thresholds(scores: list[list[float]], gold: list[set[str]]) -> list[float]:
    """Per topic, the threshold with the best F1 on these (dev) pseudo-entries."""
    out = []
    for j, t in enumerate(TOPICS):
        best_t, best_f = 0.5, -1.0
        for th in GRID:
            tp = sum(s[j] >= th and t in g for s, g in zip(scores, gold))
            fp = sum(s[j] >= th and t not in g for s, g in zip(scores, gold))
            fn = sum(s[j] < th and t in g for s, g in zip(scores, gold))
            f = prf(tp, fp, fn)[2]
            if f > best_f:
                best_t, best_f = th, f
        out.append(best_t)
    return out


# ---------- models ----------

class Majority:
    name = "majority"

    def __init__(self, train: list[LabeledText]):
        self.top = Counter(l for e in train for l in e.labels).most_common(1)[0][0]
        self.thresholds = [0.5] * len(TOPICS)

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        return [[1.0 if t == self.top else 0.0 for t in TOPICS] for _ in texts]


class TfidfTopics:
    """TF-IDF word 1–2-grams + multinomial logistic regression; C and class weighting chosen on dev."""
    kind = "topics"
    backend = "tfidf"

    def __init__(self, pipeline=None, thresholds: list[float] | None = None, meta: dict | None = None):
        self.pipeline = pipeline
        self.thresholds = thresholds or [0.5] * len(TOPICS)
        self.meta = meta or {}

    @staticmethod
    def _make(C: float, balanced: bool):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, strip_accents="unicode"),
            LogisticRegression(C=C, max_iter=2000, class_weight="balanced" if balanced else None),
        )

    @classmethod
    def fit(cls, train: list[LabeledText], dev: list[LabeledText]) -> "TfidfTopics":
        X, y = [e.text for e in train], [e.labels[0] for e in train]
        best = None
        for C in (0.5, 1, 2, 5, 10, 20, 50):
            for balanced in (False, True):
                model = cls(cls._make(C, balanced).fit(X, y))
                f = single_metrics(model.predict_proba([e.text for e in dev]), dev)["macro_f1"]
                if best is None or f > best[0]:
                    best = (f, C, balanced, model)
        f, C, balanced, model = best
        model.meta = {"C": C, "class_weight": "balanced" if balanced else None, "dev_macro_f1_subentry": f}
        return model

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        classes = list(self.pipeline.classes_)
        probs = self.pipeline.predict_proba(texts)
        return [[float(p[classes.index(t)]) if t in classes else 0.0 for t in TOPICS] for p in probs]

    def save(self, out_dir: Path, extra: dict | None = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "model.pkl", "wb") as f:
            pickle.dump(self.pipeline, f)
        meta = {"kind": "topics", "backend": "tfidf", "labels": list(TOPICS),
                "entry_thresholds": self.thresholds, **self.meta, **(extra or {})}
        (out_dir / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


class EncoderTopics:
    """Wraps a fine-tuned TopicClassifier (see model.py) with the same interface."""

    def __init__(self, model, tokenizer, thresholds: list[float]):
        self.model, self.tokenizer, self.thresholds = model, tokenizer, thresholds

    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        from .model import predict_softmax
        return predict_softmax(self.model, self.tokenizer, texts)


def load(model_dir: Path):
    """A saved topic model of either kind. Only load checkpoints you made yourself:
    the TF-IDF model is a pickle, which can run code when loaded."""
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    thresholds = [float(t) for t in meta.get("entry_thresholds", [0.5] * len(TOPICS))]
    if meta.get("backend") == "tfidf":
        with open(model_dir / "model.pkl", "rb") as f:
            return TfidfTopics(pickle.load(f), thresholds, meta)
    from .model import EncoderModel
    model, tok, _ = EncoderModel.load(model_dir)
    return EncoderTopics(model, tok, thresholds)


# ---------- evaluation ----------

def evaluate(model, on: str) -> dict:
    if on == "lemotif-test":
        test = load_lemotif_topics("test")
        return single_metrics(model.predict_proba([e.text for e in test]), test)
    if on == "lemotif-entries":
        entries = pseudo_entries(load_lemotif_topics("test"))
        preds = [decide_entry(entry_scores(model, text, journal=False)[1], model.thresholds) for text, _ in entries]
        return set_metrics(preds, [g for _, g in entries])
    raise ValueError(f"unknown test set {on!r}")


def tune_on_dev(model) -> tuple[list[float], float]:
    """Entry thresholds tuned on dev pseudo-entries, and the dev macro-F1 they reach there.
    That F1 is in-sample for the thresholds; it is only used to choose between topic models."""
    entries = pseudo_entries(load_lemotif_topics("dev"))
    scores = [entry_scores(model, text, journal=False)[1] for text, _ in entries]
    gold = [g for _, g in entries]
    thresholds = tune_entry_thresholds(scores, gold)
    return thresholds, set_metrics([decide_entry(s, thresholds) for s in scores], gold)["macro_f1"]


DESCRIPTIONS = {
    "lemotif-test": "Lemotif test split (hash-based 15%), one topic per sub-entry",
    "lemotif-entries": f"Lemotif test sub-entries joined {GROUP} at a time (pseudo-entries), topic sets",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-tfidf")
    t.add_argument("--out", type=Path, default=CHECKPOINTS_DIR / f"topics-tfidf-{date.today().isoformat()}")
    e = sub.add_parser("evaluate")
    e.add_argument("--model", required=True, help="'majority' or a checkpoint directory")
    e.add_argument("--on", choices=sorted(DESCRIPTIONS), default="lemotif-test")
    args = ap.parse_args()

    if args.cmd == "train-tfidf":
        model = TfidfTopics.fit(load_lemotif_topics("train"), load_lemotif_topics("dev"))
        model.thresholds, dev_entry = tune_on_dev(model)
        model.save(args.out, extra={"trained_on": "Lemotif train (hash split)", "selected_on": "Lemotif dev",
                                    "thresholds_tuned_on": "Lemotif dev pseudo-entries",
                                    "dev_entry_macro_f1": dev_entry})
        print(json.dumps({"out": str(args.out), **model.meta, "dev_entry_macro_f1": dev_entry}, indent=2))
        return

    if args.model == "majority":
        model = Majority(load_lemotif_topics("train"))
        model.thresholds, _ = tune_on_dev(model)
    else:
        model = load(Path(args.model))
    result = evaluate(model, args.on)
    print(json.dumps({"model": args.model, "test_set": args.on, "test_set_description": DESCRIPTIONS[args.on],
                      "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result}, indent=2))


if __name__ == "__main__":
    main()
