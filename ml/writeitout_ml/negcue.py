"""Does a sentence contain a negation cue? Used to route negated sentences to the negation-tuned
mood model (see train_negation.py). A word list, deliberately simple; it is a design choice."""
import re

NEGATION = re.compile(r"\b(not|no|never|nothing|nobody|none|neither|nor|without|hardly|cannot)\b|n't|n’t",
                      re.IGNORECASE)


def has_negation(text: str) -> bool:
    return bool(NEGATION.search(text))
