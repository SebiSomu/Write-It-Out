"""F10 needs (experimental): which needs to show, and how the writer's answers adjust that.

The model (writeitout_ml.needs) gives each of the six labels a score for the entry. A label is
shown when its score reaches the label's threshold. Every label starts at the model's default
(chosen, not fitted). The writer can answer "fits" / "doesn't fit" on shown needs and "this fits"
on the ones that weren't shown; once a label has MIN_ANSWERS answers with at least MIN_EACH of
each kind, its threshold becomes the one that agrees best with those answers.

That agreement is measured on the same answers it was fitted to (in-sample), so it is reported as
"agrees with your answers", not as accuracy. Answers are tied to the model that scored them; a
new model starts from the default again.
"""
from __future__ import annotations

LABELS = ("autonomy_satisfied", "autonomy_frustrated", "competence_satisfied",
          "competence_frustrated", "relatedness_satisfied", "relatedness_frustrated")
MIN_ANSWERS = 6
MIN_EACH = 2
LOW, HIGH = 0.5, 0.995  # a fitted threshold never leaves this range


def agreement(answers: list[tuple[float, bool]], t: float) -> float:
    return sum((s >= t) == fits for s, fits in answers) / len(answers)


def fit(answers: list[tuple[float, bool]], default: float) -> dict:
    """answers: (score, fits) for one label. Returns the threshold to use and why."""
    yes = sum(1 for _, f in answers if f)
    no = len(answers) - yes
    out = {"threshold": default, "source": "default", "answers": len(answers), "fits": yes, "doesnt_fit": no,
           "agrees_default": round(agreement(answers, default), 3) if answers else None, "agrees": None}
    if len(answers) < MIN_ANSWERS or yes < MIN_EACH or no < MIN_EACH:
        return out
    scores = sorted({s for s, _ in answers})
    cands = {default} | {(a + b) / 2 for a, b in zip(scores, scores[1:])}
    cands = {min(HIGH, max(LOW, c)) for c in cands}
    # best agreement; ties go to the candidate nearest the default (smallest change from it)
    best = max(sorted(cands), key=lambda c: (agreement(answers, c), -abs(c - default)))
    out.update(threshold=round(best, 4), source="yours", agrees=round(agreement(answers, best), 3))
    return out


def thresholds(rows: list[dict], default: float) -> dict[str, dict]:
    """rows: need_feedback rows for the current model ({"label", "score", "fits"})."""
    by: dict[str, list[tuple[float, bool]]] = {lab: [] for lab in LABELS}
    for r in rows:
        if r["label"] in by:
            by[r["label"]].append((float(r["score"]), bool(r["fits"])))
    return {lab: fit(by[lab], default) for lab in LABELS}
