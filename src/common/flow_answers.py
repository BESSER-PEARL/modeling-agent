"""Bare answers a user types (or a quick-action button sends) to an open question."""
import re

# A message that normalizes to one of these answers a pending confirmation and
# is never a pivot, whatever intent label the classifier stamped on it.
FLOW_ANSWER_TOKENS = {
    "replace", "replace it", "keep", "keep it", "keep both",
    "keep it and add alongside", "add alongside", "new tab",
    "create in a new tab", "confirm", "confirm apply the change",
    "apply the change", "go ahead", "yes", "no", "cancel", "ok",
}


def normalize_flow_token(message: str) -> str:
    """Lowercase, strip punctuation/dashes, collapse whitespace."""
    cleaned = re.sub(r"[^\w\s]", " ", (message or "").lower())
    return " ".join(cleaned.split())


# A yes in the languages the editor speaks.
_YES_WORDS = {"yes", "yeah", "yep", "ok", "okay", "confirm", "oui", "ja", "jo", "sí", "si", "sim"}


def is_bare_yes(message: str) -> bool:
    """True when the whole message is one or two yes words ("oui", "yes ok")."""
    words = normalize_flow_token(message).split()
    return 0 < len(words) <= 2 and all(word in _YES_WORDS for word in words)


def is_bare_flow_answer(message: str) -> bool:
    return normalize_flow_token(message) in FLOW_ANSWER_TOKENS
