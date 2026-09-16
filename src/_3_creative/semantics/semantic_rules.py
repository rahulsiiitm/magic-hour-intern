"""Shared deterministic lexical signals for caption semantics and chunking."""

EXCITED_WORDS = frozenset({
    "amazing", "incredible", "huge", "massive", "largest", "insane",
    "crazy", "powerful", "excited", "breakthrough", "everything", "fastest",
    "best", "love", "wow", "finally", "game-changing", "gamechanging",
})

SERIOUS_WORDS = frozenset({
    "warning", "dangerous", "failure", "fail", "critical", "serious", "risk",
    "problem", "issue", "mistake", "never", "important", "scared", "die",
    "dead", "death", "kill", "killing", "gun", "danger", "impossible",
    "trapped", "void", "terrifying",
})

TONE_ALIASES = {
    "critically": "critical",
    "dangerous": "danger",
    "excite": "excited",
    "exciting": "excited",
    "insanely": "insane",
    "power": "powerful",
    "powerfully": "powerful",
    "terrified": "terrifying",
    "terrify": "terrifying",
}

EMPHASIS_WORDS = EXCITED_WORDS | SERIOUS_WORDS
