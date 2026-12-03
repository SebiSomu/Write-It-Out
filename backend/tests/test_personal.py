"""F11 personalization: ridge fit, prequential order (no peeking) and the 'used' gate."""
import random

from app import personal


def x(v, a=3.0, m=None):
    return {"valence": v, "arousal": a, "min_valence": v if m is None else m}


def test_base_maps_the_display_band_onto_minus1_1():
    assert personal.base(x(3.0)) == 0.0
    assert personal.base(x(4.0)) == 1.0 and personal.base(x(2.0)) == -1.0
    assert personal.base(x(4.6)) == 1.0 and personal.base(x(1.2)) == -1.0


def test_ridge_recovers_a_linear_relation_and_shrinks_with_alpha():
    rng = random.Random(0)
    xs = [x(rng.uniform(2, 4), rng.uniform(2, 4)) for _ in range(200)]
    ys = [0.8 * (p["valence"] - 3) - 0.1 for p in xs]
    r = personal.Ridge(xs, ys, alpha=1e-6)
    assert abs(r.predict(x(3.5)) - (0.8 * 0.5 - 0.1)) < 1e-3
    small = personal.Ridge(xs[:6], ys[:6], alpha=1e-6).coef
    big = personal.Ridge(xs[:6], ys[:6], alpha=100.0).coef
    assert sum(abs(c) for c in big) < sum(abs(c) for c in small)


def test_constant_feature_is_harmless():
    xs = [x(3.0 + i / 10, a=3.0) for i in range(6)]
    r = personal.Ridge(xs, [0.1 * i for i in range(6)])
    assert -1.0 <= r.predict(x(3.2)) <= 1.0


def test_prequential_never_uses_the_entry_itself():
    items = [{"id": i, "created_at": f"2026-11-{i + 1:02d}", "y": (0.9 if i == 7 else 0.0), "x": x(3.0)}
             for i in range(10)]
    steps = personal.evaluate(items)["steps"]
    # Entry 7 has an outlying label; its own prediction can't know about it.
    s7 = next(s for s in steps if s["id"] == 7)
    assert s7["average"] == 0.0 and s7["personal"] == 0.0 and s7["labels_before"] == 7
    assert steps[0]["average"] is None and steps[4]["personal"] is None and steps[5]["personal"] is not None


def test_personal_beats_base_when_the_writer_is_consistently_offset():
    # The model reads everything about neutral; this writer's labels track wording but sit higher.
    rng = random.Random(1)
    items = []
    for i in range(40):
        v = rng.uniform(2.6, 3.4)
        items.append({"id": i, "created_at": f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}",
                      "y": 0.4 + 1.5 * (v - 3), "x": x(v, rng.uniform(2.8, 3.2))})
    ev = personal.evaluate(items)
    s = ev["summary"]
    assert s["n"] == 35 and s["mae_personal"] < s["mae_base"] and s["mae_personal"] < s["mae_average"]
    assert s["ci_vs_base"][1] < 0
    assert personal.usable(s)
    assert ev["curve"][-1]["personal"] == s["mae_personal"]


def test_not_used_without_enough_evidence():
    assert not personal.usable(None)
    s = {"n": 9, "mae_personal": 0.1, "mae_average": 0.2, "ci_vs_base": [-0.3, -0.1]}
    assert not personal.usable(s)
    assert not personal.usable(s | {"n": 12, "ci_vs_base": [-0.3, 0.05]})
    assert not personal.usable(s | {"n": 12, "mae_average": 0.05})
    assert personal.usable(s | {"n": 12})


def test_reads_uses_the_neutral_band():
    assert personal.reads(0.2) == "pleasant" and personal.reads(-0.2) == "unpleasant"
    assert personal.reads(0.05) == "about neutral"
