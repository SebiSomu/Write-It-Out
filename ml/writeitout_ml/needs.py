"""F10 needs (experimental): Self-Determination Theory needs per entry, by zero-shot NLI.

Six labels: autonomy, competence and relatedness, each satisfied or frustrated. SDT scores
satisfaction and frustration separately (Chen et al. 2015, Motivation and Emotion 39,
doi:10.1007/s11031-014-9450-1), so an entry can show both for the same need.

How: each sentence is the NLI premise; the hypotheses are the 24 items of the Basic Psychological
Need Satisfaction and Frustration Scale (BPNSFS, Chen et al. 2015), four per label, worded as
printed in Kuźma et al. 2020 (Frontiers in Psychology 10:3034, doi:10.3389/fpsyg.2019.03034,
CC BY). Using the validated items instead of our own wording means the hypotheses say what the
scale's authors meant by each need. A label's score for a sentence is the highest entailment
probability over its four items; its score for the entry is the highest over sentences, and that
sentence is returned as the evidence.

Entailment probability, two ways (model.json "entailment" picks one; `try` prints both):
- "two_way": softmax over the contradiction and entailment logits only (neutral dropped), as in
  Hugging Face's multi-label zero-shot pipeline. On the first real test, unrelated needs often
  scored 0.75-0.89, close to the 0.9 threshold.
- "three_way": softmax over all three labels, so "neutral" (the sentence says nothing about this)
  takes probability away from entailment.
The label order is read from the model's own config, never assumed.

Nothing here is trained and there is no labelled journal data to test it on. One annotated
corpus exists (Alharthi et al. 2017, tweets; used by Stajner et al. 2021, ACL) but isn't linked
anywhere public. So the app shows a need only above a threshold, and the writer's "fits" /
"doesn't fit" answers adjust that threshold per label (backend/app/needs.py).

    python -m writeitout_ml.needs download          # ~0.7 GB, once; saves checkpoints/needs-nli/
    python -m writeitout_ml.needs try "I had to stay late again. My boss decides everything."
    python -m writeitout_ml.needs bench             # once per computer: picks the fastest settings

Speed. The downloaded weights are float16. Some CPUs compute float16 fast, many laptop CPUs don't
(it was about 2x faster than float32 on one cloud CPU, and can be much slower on others). `bench`
times float16 and float32, each with and without sorting the pairs by length (less padding), on
six sample sentences, checks the scores stay within 0.01 of the float16 run, and saves the fastest
setting in model.json ("compute_dtype", "sort_by_length"). The model is the same either way; only
the arithmetic precision and batching change, so scores move by about 0.002 at most.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from .paths import CHECKPOINTS_DIR

DEFAULT_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"   # MIT; MNLI-m 0.903 per its model card
OUT_NAME = "needs-nli"
MAX_LENGTH = 128
BATCH = 32

LABELS = ("autonomy_satisfied", "autonomy_frustrated", "competence_satisfied",
          "competence_frustrated", "relatedness_satisfied", "relatedness_frustrated")

# BPNSFS items, verbatim as printed in Kuźma et al. 2020, Table 1 (item 24's grammar included).
ITEMS = {
    "autonomy_satisfied": (
        "I feel that my decisions reflect what I really want",
        "I feel I have been doing what really interests me",
        "I feel my choices express who I really am",
        "I feel a sense of choice and freedom in the things I undertake",
    ),
    "autonomy_frustrated": (
        "I feel forced to do many things I wouldn't choose to do",
        "I feel pressured to do too many things",
        "Most of the things I do feel like 'I have to'",
        "My daily activities feel like a chain of obligations",
    ),
    "relatedness_satisfied": (
        "I feel close and connected with other people who are important to me",
        "I feel connected with people who care for me, and for whom I care",
        "I experience a warm feeling with the people I spend time with",
        "I feel that the people I care about also care about me",
    ),
    "relatedness_frustrated": (
        "I feel that people who are important to me are cold and distant toward me",
        "I feel excluded from the group I want to belong to",
        "I have the impression that people I spend time with dislike me",
        "I feel the relationships I have are just superficial",
    ),
    "competence_satisfied": (
        "I feel competent to achieve my goals",
        "I feel I can successfully complete difficult tasks",
        "I feel capable at what I do",
        "I feel confident that I can do things well",
    ),
    "competence_frustrated": (
        "I feel like a failure because of the mistakes I make",
        "I feel insecure about my abilities",
        "I have serious doubts about whether I can do things well",
        "I feel disappointed with many of my performance",
    ),
}

# Chosen, not fitted: a need is shown when its entry score reaches this, until the writer's own
# answers give a better threshold for that label.
DEFAULT_THRESHOLD = 0.9

DTYPES = {"float16": torch.float16, "float32": torch.float32}

# For `bench` only: six everyday journal-style sentences written for timing, not data.
BENCH_SENTENCES = (
    "I had to stay late at work again because my boss decided everything at the last minute.",
    "Today I finally finished the project and it felt good to see it working.",
    "My sister called and we talked for an hour, which made me feel a lot less alone.",
    "I keep making the same mistakes and I'm starting to doubt I'm good at this.",
    "Nobody answered my messages in the group chat.",
    "I chose to spend the evening reading instead of going out.",
)


def bench(path: Path) -> dict:
    """Time every setting on BENCH_SENTENCES and save the fastest one that keeps the scores within
    0.01 of the float16, unsorted run into model.json. Returns the timings."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = Path(path)
    meta_path = path / "model.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(path)
    texts = list(BENCH_SENTENCES)
    results, ref = [], None
    for dtype in ("float16", "float32"):
        model = AutoModelForSequenceClassification.from_pretrained(path, dtype=DTYPES[dtype])
        for sort in (False, True):
            nli = NliNeeds(model, tok, {**meta, "sort_by_length": sort})
            nli.sentence_scores(texts[:1])  # warm-up, not timed
            t0 = time.perf_counter()
            scores = nli.sentence_scores(texts)
            took = time.perf_counter() - t0
            if ref is None:
                ref = scores
            diff = max(abs(a[l] - b[l]) for a, b in zip(ref, scores) for l in LABELS)
            results.append({"compute_dtype": dtype, "sort_by_length": sort,
                            "seconds_per_sentence": round(took / len(texts), 2), "max_score_diff": round(diff, 4)})
            print(f"{dtype:8s} sorted={str(sort):5s}  {took / len(texts):6.2f} s/sentence  "
                  f"max score diff {diff:.4f}", flush=True)
        del model
    ok = [r for r in results if r["max_score_diff"] <= 0.01]
    best = min(ok, key=lambda r: r["seconds_per_sentence"])
    meta.update({"compute_dtype": best["compute_dtype"], "sort_by_length": best["sort_by_length"],
                 "bench": {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "results": results}})
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved: {best['compute_dtype']}, sorted={best['sort_by_length']} "
          f"({best['seconds_per_sentence']} s/sentence) in {meta_path}")
    return {"best": best, "results": results}


def label_index(id2label: dict, name: str) -> int | None:
    for i, lab in id2label.items():
        if str(lab).lower().startswith(name):
            return int(i)
    return None


class NliNeeds:
    def __init__(self, model, tokenizer, meta: dict):
        self.model, self.tokenizer, self.meta = model.eval(), tokenizer, meta
        id2label = model.config.id2label
        self.entail = label_index(id2label, "entail")
        self.contra = label_index(id2label, "contra")
        if self.entail is None:
            raise ValueError(f"model has no entailment label: {id2label}")
        self.items = meta.get("items") or ITEMS
        self.threshold = float(meta.get("default_threshold", DEFAULT_THRESHOLD))
        self.mode = meta.get("entailment", "two_way")
        self.sort = bool(meta.get("sort_by_length", False))
        if self.mode not in ("two_way", "three_way"):
            raise ValueError(f"unknown entailment mode {self.mode!r}")

    @classmethod
    def load(cls, path: Path) -> "NliNeeds":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        meta = json.loads((Path(path) / "model.json").read_text(encoding="utf-8"))
        dtype = DTYPES.get(meta.get("compute_dtype", ""))
        model = AutoModelForSequenceClassification.from_pretrained(path, **({"dtype": dtype} if dtype else {}))
        return cls(model, AutoTokenizer.from_pretrained(path), meta)

    @torch.no_grad()
    def entailment(self, pairs: list[tuple[str, str]], mode: str | None = None) -> list[float]:
        return self.entailment_both(pairs)[mode or self.mode]

    @torch.no_grad()
    def entailment_both(self, pairs: list[tuple[str, str]]) -> dict[str, list[float]]:
        if self.sort and len(pairs) > BATCH:
            # Similar lengths in a batch means less padding; results are put back in input order.
            order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
            got = self._entailment_both([pairs[i] for i in order])
            back = {k: [0.0] * len(pairs) for k in got}
            for k, vals in got.items():
                for i, v in zip(order, vals):
                    back[k][i] = v
            return back
        return self._entailment_both(pairs)

    def _entailment_both(self, pairs: list[tuple[str, str]]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {"two_way": [], "three_way": []}
        for i in range(0, len(pairs), BATCH):
            chunk = pairs[i:i + BATCH]
            enc = self.tokenizer([p for p, _ in chunk], [h for _, h in chunk], truncation="only_first",
                                 max_length=MAX_LENGTH, padding=True, return_tensors="pt")
            logits = self.model(**enc).logits.float()
            three = torch.softmax(logits, dim=-1)[:, self.entail]
            two = torch.softmax(logits[:, [self.contra, self.entail]], dim=-1)[:, 1] if self.contra is not None else three
            out["two_way"].extend(two.tolist())
            out["three_way"].extend(three.tolist())
        return out

    def sentence_scores(self, texts: list[str], mode: str | None = None,
                        _probs: list[float] | None = None) -> list[dict[str, float]]:
        """Per sentence, per label: max entailment over that label's items."""
        hyps = [(lab, h) for lab in LABELS for h in self.items[lab]]
        pairs = [(t, h) for t in texts for _, h in hyps]
        probs = _probs if _probs is not None else (self.entailment(pairs, mode) if pairs else [])
        rows = []
        for k in range(len(texts)):
            row = probs[k * len(hyps):(k + 1) * len(hyps)]
            scores: dict[str, float] = {}
            for (lab, _), p in zip(hyps, row):
                scores[lab] = max(scores.get(lab, 0.0), p)
            rows.append(scores)
        return rows


def entry_needs(scores: list[dict[str, float]], spans: list[tuple[int, int]]) -> dict:
    """Entry score per label = best sentence; that sentence is the evidence."""
    out = {}
    for lab in LABELS:
        if not scores:
            continue
        k = max(range(len(scores)), key=lambda i: scores[i][lab])
        out[lab] = {"score": round(scores[k][lab], 3), "start": spans[k][0], "end": spans[k][1]}
    return out


def download(model_id: str = DEFAULT_MODEL, out: Path | None = None) -> Path:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    out = Path(out or CHECKPOINTS_DIR / OUT_NAME)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    if label_index(model.config.id2label, "entail") is None:
        raise SystemExit(f"{model_id} is not an NLI model (labels: {model.config.id2label})")
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "model.json").write_text(json.dumps({
        "kind": "needs", "base_model": model_id, "trained_on": None,
        "method": "zero-shot NLI, BPNSFS items as hypotheses (Chen et al. 2015; wording from Kuzma et al. 2020)",
        "labels": list(LABELS), "items": ITEMS, "default_threshold": DEFAULT_THRESHOLD, "entailment": "two_way",
        "id2label": {str(k): v for k, v in model.config.id2label.items()},
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download the NLI model into checkpoints/needs-nli/")
    d.add_argument("--model", default=DEFAULT_MODEL)
    d.add_argument("--out", type=Path)
    t = sub.add_parser("try", help="score a text and print the per-sentence scores and the time taken")
    t.add_argument("text")
    t.add_argument("--model", type=Path, default=CHECKPOINTS_DIR / OUT_NAME)
    b = sub.add_parser("bench", help="time float16/float32 and sorting on this computer; save the fastest")
    b.add_argument("--model", type=Path, default=CHECKPOINTS_DIR / OUT_NAME)
    args = ap.parse_args()
    if args.cmd == "bench":
        bench(args.model)
        return
    if args.cmd == "download":
        print(f"saved to {download(args.model, args.out)}")
        return
    from .segment import sentences
    nli = NliNeeds.load(args.model)
    spans = sentences(args.text)
    texts = [s.text for s in spans]
    pairs = [(t, h) for t in texts for lab in LABELS for h in nli.items[lab]]
    t0 = time.perf_counter()
    both = nli.entailment_both(pairs) if pairs else {"two_way": [], "three_way": []}
    took = time.perf_counter() - t0
    two = nli.sentence_scores(texts, _probs=both["two_way"])
    three = nli.sentence_scores(texts, _probs=both["three_way"])
    print(f"{'':28s} two_way  three_way   (in use: {nli.mode}; < = at or above {nli.threshold})")
    for s, a, b in zip(spans, two, three):
        print(s.text)
        for lab in LABELS:
            ma = "<" if a[lab] >= nli.threshold else " "
            mb = "<" if b[lab] >= nli.threshold else " "
            print(f"    {lab:24s} {a[lab]:.3f} {ma}   {b[lab]:.3f} {mb}")
    print(f"{len(spans)} sentences x {sum(len(v) for v in nli.items.values())} items in {took:.1f} s")


if __name__ == "__main__":
    main()
