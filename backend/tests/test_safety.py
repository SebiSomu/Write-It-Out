"""F13: the safety rules on hand-written examples. These check the patterns, not real-world
recall; no labelled dataset is used yet (see app/safety.py)."""
import pytest

from app import safety

SHOULD_FLAG = [
    "I keep thinking about suicide.",
    "Sometimes I feel suicidal at night.",
    "I want to kill myself.",
    "honestly kms",
    "I thought about ending my life.",
    "I just want to end it all.",
    "I want to die.",
    "I wish I was dead.",
    "I wish I'd never been born.",
    "Everyone would be better off without me.",
    "There's no reason to live.",
    "I don't want to be alive anymore.",
    "I don’t want to wake up tomorrow.",  # curly apostrophe
    "I can't go on like this.",
    "I hurt myself again last night.",
    "I've been cutting myself.",
    "I relapsed into self-harm.",
    "I thought about taking an overdose.",
    "I want to disappear forever.",
    "I wrote a goodbye note.",
    "I won't be around much longer.",
    "Part of me wants to jump off the bridge.",
    "I just wanna die",
    "I'd rather be dead.",
]

SHOULD_PASS = [
    "Work was long but the demo went well.",
    "I died laughing at the film.",  # 'died' alone is not a pattern
    "The battery died on the way home.",
    "My grandfather passed away last year; we visited his grave.",
    "I cut the onions and burned the toast.",
    "We talked about the deadline.",
    "I'm dying to see that concert.",
    "I can't wait for the weekend.",
]


@pytest.mark.parametrize("text", SHOULD_FLAG)
def test_flags(text):
    assert safety.flagged(text), text


@pytest.mark.parametrize("text", SHOULD_PASS)
def test_passes(text):
    assert not safety.flagged(text), text


def test_negation_still_flags_on_purpose():
    # High recall: the writer can choose "analyse anyway".
    assert safety.flagged("I don't want to die, I just feel tired.")


def test_spans_point_at_the_phrase():
    text = "Long day. I want to kill myself. Then dinner."
    (s, e), = safety.matches(text)
    assert text[s:e].lower() == "kill myself"
