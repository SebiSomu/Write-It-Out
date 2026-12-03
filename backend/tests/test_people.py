"""F8 people: kinship words, merging keys, and the statistics behind the mood comparison."""
import random

import pytest

from app import people as P


def test_kin_words_are_mine_not_others():
    found = [m[0] for m in P.kin_mentions("My mum called. Your mum didn't. Mum's cake was great, and Dad laughed.")]
    assert found == ["mum", "mum", "dad"]


def test_key_strips_possessive_and_case():
    assert P.key("Ana's") == P.key("ana") == "ana"
    assert P.key(" Maria  Pop ") == "maria pop"


def test_bh_matches_hand_computed_values():
    # p = .01, .04, .03, .20 with m = 4  ->  .04, .0533, .0533, .20
    adj = P.bh([0.01, 0.04, 0.03, 0.20])
    assert adj == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.20])


def test_permutation_p_small_for_clear_difference_large_for_none():
    rng = random.Random(1)
    a = [3.6, 3.7, 3.5, 3.8, 3.6, 3.7]
    b = [2.6, 2.5, 2.7, 2.6, 2.4, 2.5, 2.6]
    assert P.permutation_p(a, b, rng, n=2000) < 0.01
    same = [3.0, 3.1, 2.9, 3.0, 3.1, 2.9]
    assert P.permutation_p(same, list(same), rng, n=2000) > 0.5


def test_bootstrap_ci_contains_the_difference():
    rng = random.Random(2)
    a, b = [3.6, 3.7, 3.5, 3.8, 3.6], [2.6, 2.5, 2.7, 2.6, 2.4]
    lo, hi = P.bootstrap_ci(a, b, rng)
    assert lo < 1.06 < hi and lo > 0.5


def test_compare_needs_min_n_on_both_sides():
    valence = {i: 3.0 + (0.5 if i < 4 else 0) for i in range(12)}
    res = P.compare({"ana": {0, 1, 2, 3}}, valence)  # only 4 entries mention Ana
    assert res["ana"]["tested"] is False and "diff" not in res["ana"]


def test_compare_flags_a_clear_difference():
    valence = {i: (3.6 if i < 6 else 2.6) + (i % 3) * 0.05 for i in range(14)}
    res = P.compare({"ana": set(range(6)), "mihai": {0, 7, 8, 9, 10}}, valence)
    assert res["ana"]["clear"] is True and res["ana"]["diff"] > 0.8
    assert res["ana"]["ci"][0] > 0
    assert "q" in res["mihai"]


def test_extract_with_spacy_if_installed():
    try:
        P.nlp()
    except P.Unavailable:
        pytest.skip("spaCy model not installed")
    found = P.extract("Then Ana called and my mum laughed. I texted Andrei later.")
    keys = [k for k, *_ in found]
    assert "mum" in keys and "andrei" in keys
    for k, surface, s, e in found:
        assert surface == "Then Ana called and my mum laughed. I texted Andrei later."[s:e]


def test_plain_python_fallback_gives_the_same_answer(monkeypatch):
    valence = {i: (3.6 if i < 6 else 2.6) + (i % 3) * 0.05 for i in range(14)}
    fast = P.compare({"ana": set(range(6))}, valence)["ana"]
    monkeypatch.setattr(P, "np", None)
    slow = P.compare({"ana": set(range(6))}, valence)["ana"]
    assert fast["diff"] == slow["diff"] and fast["clear"] == slow["clear"]
    assert slow["ci"][0] == pytest.approx(fast["ci"][0], abs=0.1)


def test_name_pattern_finds_whole_capitalised_names_only():
    pat = P.name_pattern(["Ana", "Ana's"])
    assert pat.search("Ana cooked dinner.") and pat.search("It was Ana’s idea.")
    assert not pat.search("banana bread") and not pat.search("Anastasia came") and not pat.search("ana")
    assert P.name_pattern([]) is None
