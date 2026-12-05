"""F11: personalization. A small ridge model learns, from the feelings you name (F2), how your
own sense of an entry differs from the mood model's reading of its wording.

Target: the valence of the word you named, on -1..1: its column on the How We Feel grid (placed by
the writer, see feelings.py), or for your own words the NRC VAD Lexicon when installed. It is
looked up when the model runs, so changing the grid file changes the targets. Entries named with a
word that has no position are skipped.

Three predictors are compared, all on the -1..1 scale:
- base:     the mood model alone, its entry valence put on -1..1 the way the app draws it: the
            2.0–4.0 display band (frontend/src/lib/mood.ts) stretched to -1..1, i.e. v - 3,
            clamped. (Mapping the full 1–5 scale instead, (v - 3) / 2, would make the model look
            worse than it is, because its outputs are compressed.)
- average:  the mean of your earlier labels (a personal model has to beat this to be worth it);
- personal: ridge regression on the mood model's outputs, fitted on your earlier labels.

Evaluation is prequential: entries are taken in the order they were written, and each one is
predicted only from the labels before it, then added. The error curve against the number of
labels is the headline result. Nothing is tuned on your data: the features, ALPHA and MIN_FIT
are fixed here.
"""
import random
from statistics import fmean, pstdev

FEATURES = ("valence", "arousal", "min_valence")  # entry mean valence/arousal, lowest sentence valence
ALPHA = 1.0        # ridge penalty on standardised features, fixed in advance
MIN_FIT = 5        # labels before the personal model makes a prediction
MIN_USE = 10       # prequential predictions before the app may use the personal model
BOOTSTRAPS = 2000
NEUTRAL_BAND = 0.1  # 0.2 on the 1–5 scale, the mood trace's threshold


def base(f: dict) -> float:
    return max(-1.0, min(1.0, f["valence"] - 3.0))


def features(result: dict) -> dict | None:
    """The model features of one cached analysis, or None when it has no mood reading."""
    entry = result.get("entry")
    vals = [s["valence"] for s in result.get("sentences", []) if "valence" in s]
    if not entry or not vals:
        return None
    return {"valence": entry["valence"], "arousal": entry["arousal"], "min_valence": min(vals)}


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting; a is small and positive definite here."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in reversed(range(n)):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


class Ridge:
    """Ridge regression with an unpenalised intercept, on features standardised with the
    training data's own mean and SD (a feature with SD 0 contributes nothing)."""

    def __init__(self, xs: list[dict], ys: list[float], alpha: float = ALPHA):
        self.mu = {k: fmean(x[k] for x in xs) for k in FEATURES}
        self.sd = {k: pstdev([x[k] for x in xs]) or 1.0 for k in FEATURES}
        z = [self._z(x) for x in xs]
        self.intercept = fmean(ys)
        yc = [y - self.intercept for y in ys]
        d = len(FEATURES)
        a = [[sum(r[i] * r[j] for r in z) + (alpha if i == j else 0.0) for j in range(d)] for i in range(d)]
        b = [sum(r[i] * y for r, y in zip(z, yc)) for i in range(d)]
        self.coef = _solve(a, b)

    def _z(self, x: dict) -> list[float]:
        return [(x[k] - self.mu[k]) / self.sd[k] for k in FEATURES]

    def predict(self, x: dict) -> float:
        y = self.intercept + sum(c * v for c, v in zip(self.coef, self._z(x)))
        return max(-1.0, min(1.0, y))


def reads(v: float) -> str:
    return "pleasant" if v >= NEUTRAL_BAND else "unpleasant" if v <= -NEUTRAL_BAND else "about neutral"


def paired_ci(diffs: list[float], seed: int = 0, n: int = BOOTSTRAPS) -> tuple[float, float]:
    """Percentile 95% interval for the mean of paired differences (resampling entries)."""
    rng = random.Random(seed)
    means = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def evaluate(items: list[dict]) -> dict:
    """items: [{"id", "created_at", "y", "x": features}], in any order. Returns every step of the
    prequential run, the cumulative error curve and a summary over the steps where all three
    predictors exist (from the MIN_FIT-th label on)."""
    items = sorted(items, key=lambda i: (i["created_at"], i["id"]))
    steps = []
    for t, it in enumerate(items):
        before = items[:t]
        b = base(it["x"])
        avg = fmean(p["y"] for p in before) if before else None
        pers = Ridge([p["x"] for p in before], [p["y"] for p in before]).predict(it["x"]) if t >= MIN_FIT else None
        steps.append({
            "id": it["id"], "created_at": it["created_at"], "labels_before": t, "y": round(it["y"], 3),
            "base": round(b, 3), "average": None if avg is None else round(avg, 3),
            "personal": None if pers is None else round(pers, 3),
        })

    scored = [s for s in steps if s["personal"] is not None]
    curve, sums = [], {"base": 0.0, "average": 0.0, "personal": 0.0}
    for k, s in enumerate(scored, 1):
        for m in sums:
            sums[m] += abs(s[m] - s["y"])
        curve.append({"labels": s["labels_before"], **{m: round(v / k, 3) for m, v in sums.items()}})

    summary = None
    if scored:
        err = {m: [abs(s[m] - s["y"]) for s in scored] for m in sums}
        diff = [p - b for p, b in zip(err["personal"], err["base"])]
        diff_avg = [p - a for p, a in zip(err["personal"], err["average"])]
        summary = {
            "n": len(scored), **{f"mae_{m}": round(fmean(e), 3) for m, e in err.items()},
            "diff_vs_base": round(fmean(diff), 3),
            "ci_vs_base": [round(x, 3) for x in paired_ci(diff)] if len(scored) >= 2 else None,
            "diff_vs_average": round(fmean(diff_avg), 3),
            "ci_vs_average": [round(x, 3) for x in paired_ci(diff_avg, seed=1)] if len(scored) >= 2 else None,
        }
    return {"steps": steps, "curve": curve, "summary": summary}


def usable(summary: dict | None) -> bool:
    """The app shows the personal reading only once it has clearly beaten the mood model alone
    (the 95% interval of the error difference is below 0) and is no worse than your average."""
    return bool(summary and summary["n"] >= MIN_USE and summary["ci_vs_base"]
                and summary["ci_vs_base"][1] < 0 and summary["mae_personal"] <= summary["mae_average"])
