"""F5: which emotions may suggest feeling words, and which words they suggest."""
from app import emotions, feelings

DEV = {
    "fear": {"precision": 0.69, "recall": 0.7, "f1": 0.7, "support": 90},
    "nervousness": {"precision": 0.53, "recall": 0.38, "f1": 0.44, "support": 21},
    "anger": {"precision": 0.45, "recall": 0.52, "f1": 0.48, "support": 195},   # precision too low
    "pride": {"precision": 0.78, "recall": 0.47, "f1": 0.58, "support": 15},    # too few dev examples
    "realization": {"precision": 0.9, "recall": 0.2, "f1": 0.3, "support": 127},  # no word
    "neutral": {"precision": 0.61, "recall": 0.8, "f1": 0.69, "support": 1766},
    "joy": {"precision": 0.55, "recall": 0.59, "f1": 0.57, "support": 172},
    "sadness": {"precision": 0.64, "recall": 0.5, "f1": 0.56, "support": 143},
}
META = {"name": "emotions-1", "dev_per_label": DEV}


def sent(start, end, *labels):
    return {"start": start, "end": end, "emotions": [{"label": l, "p": p, "above": a} for l, p, a in labels]}


def result(*sentences):
    return {"models": {"emotions": "emotions-1"}, "sentences": list(sentences)}


def test_every_mapped_word_is_in_the_vocabulary():
    assert set(emotions.EMOTION_WORDS) == set(_labels())
    for words in emotions.EMOTION_WORDS.values():
        assert set(words) <= set(feelings.WORDS)


def _labels():
    # the 28 GoEmotions labels, as the ML package names them
    return ("admiration amusement anger annoyance approval caring confusion curiosity desire disappointment "
            "disapproval disgust embarrassment excitement fear gratitude grief joy love nervousness optimism pride "
            "realization relief remorse sadness surprise neutral").split()


def test_usable_follows_the_dev_rule():
    assert sorted(emotions.usable(DEV)) == ["fear", "joy", "nervousness", "sadness"]
    assert emotions.usable(None) == [] and emotions.usable({}) == []


def test_hints_rank_by_sentences_and_skip_fallback_labels():
    r = result(sent(0, 10, ("fear", 0.6, True)),
               sent(11, 20, ("fear", 0.9, True), ("sadness", 0.7, True)),
               sent(21, 30, ("joy", 0.3, False)),             # decide() fallback: not above threshold
               sent(31, 40, ("anger", 0.95, True)))           # not usable on dev
    h = emotions.hints(r, META)
    assert [x["emotion"] for x in h["hints"]] == ["fear", "sadness"]
    assert h["hints"][0]["sentences"][0] == {"start": 11, "end": 20, "p": 0.9}
    assert h["hints"][0]["words"] == ["scared", "frightened", "anxious", "worried"]
    assert [u["emotion"] for u in h["usable"]] == ["fear", "sadness", "joy", "nervousness"]
    assert h["missing_dev_scores"] is False


def test_words_are_not_repeated_across_hints():
    r = result(sent(0, 5, ("fear", 0.9, True)), sent(6, 9, ("fear", 0.8, True)), sent(10, 15, ("nervousness", 0.7, True)))
    h = emotions.hints(r, META)
    assert h["hints"][1]["emotion"] == "nervousness" and h["hints"][1]["words"] == ["nervous", "tense"]


def test_no_model_no_hints_and_no_dev_scores_no_words():
    assert emotions.hints(result(sent(0, 5, ("fear", 0.9, True))), None) is None
    assert emotions.hints({"models": {"emotions": None}, "sentences": []}, META) is None
    h = emotions.hints(result(sent(0, 5, ("fear", 0.9, True))), {"name": "e", "thresholds": []})
    assert h["hints"] == [] and h["missing_dev_scores"] is True


def test_at_most_three_hints():
    r = result(sent(0, 1, ("fear", 0.9, True), ("joy", 0.8, True), ("sadness", 0.7, True), ("nervousness", 0.6, True)))
    assert len(emotions.hints(r, META)["hints"]) == 3
