"""F13: safety. Finds language about self-harm or not wanting to be alive, so the app can stop
analysing that entry and show a supportive message with a link to Find A Helpline.

Design choices:
- High recall over precision. A missed entry gets mood charts and prompts it should not get; a
  false alarm costs one click ("analyse this entry anyway"), which the writer can always make.
- Rules only, for now: phrase patterns written by hand. The plan's small classifier needs labelled
  data that isn't in this project yet, so none is shipped and no accuracy is claimed. The patterns
  are tested on hand-written examples (tests/test_safety.py), not on a real dataset.
- Runs locally on the entry text; nothing is stored except the writer's "analyse anyway" choice,
  tied to the text's hash so an edit re-checks the entry.
- Negation is not handled on purpose ("I don't want to die" still matches): with high recall,
  the writer decides.
"""
import re

# Each pattern is matched case-insensitively on the text with curly apostrophes made straight.
_ME = r"(?:my ?self|me)"
PATTERNS = [
    r"\bsuicid\w*",
    r"\bkill(?:ing|ed)? " + _ME + r"\b",
    r"\bkms\b",
    r"\bunalive\w*",
    r"\b(?:end|ending|ended|take|taking|took) (?:my|my own) life\b",
    r"\bend(?:ing)? it all\b",
    r"\bend it\b(?= (?:now|tonight|today|soon|for good)\b)",
    r"\b(?:want|wanted|wanting|wish|wished) (?:to )?(?:be )?(?:die|dead|disappear(?: forever)?)\b",
    r"\b(?:i|i'd|i'm) (?:rather|just want to|wanna) (?:be )?(?:die|dead)\b",
    r"\bwanna die\b",
    r"\bwish (?:i|i'd) (?:was|were|had)? ?(?:dead|never been born|not here|not alive|gone)\b",
    r"\bbetter off (?:dead|without me|if i (?:was|were)n't (?:here|around|alive))\b",
    r"\b(?:no|nothing to|no point|no reason to) (?:reason to )?(?:live|living|keep living|go on)\b",
    r"\bno point (?:in )?(?:living|being alive|going on|anymore)\b",
    r"\b(?:don't|do not|dont) want to (?:live|be alive|exist|wake up|be here)(?: anymore)?\b",
    r"\b(?:can't|cannot|cant) (?:go on|keep going|do this anymore|take it anymore)\b",
    r"\b(?:never|not) wake up\b",
    r"\b(?:hurt|hurting|harm|harming|cut|cutting|burn|burning) " + _ME + r"\b",
    r"\bself[- ]?harm\w*",
    r"\bself[- ]?injur\w*",
    r"\b(?:overdose|overdosing|od on)\b",
    r"\b(?:hang|hanging|drown|drowning|shoot|shooting|poison|poisoning) " + _ME + r"\b",
    r"\bjump(?:ing)? (?:off|in front of)\b",
    r"\bslit (?:my )?wrists?\b",
    r"\b(?:goodbye|suicide) (?:note|letter)\b",
    r"\b(?:not|won't|wont|will not) (?:be )?(?:here|around) (?:anymore|much longer|for long)\b",
    r"\bdisappear forever\b",
]
_RX = re.compile("|".join(f"(?:{p})" for p in PATTERNS), re.IGNORECASE)

def matches(text: str) -> list[tuple[int, int]]:
    """Character spans that matched. Not shown to the writer; used by tests and as a yes/no."""
    norm = text.replace("’", "'").replace("‘", "'")
    return [m.span() for m in _RX.finditer(norm)]


def flagged(text: str) -> bool:
    return bool(matches(text))
