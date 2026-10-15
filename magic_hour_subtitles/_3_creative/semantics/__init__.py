"""Layer 3: Semantics subsystem."""

from .phrase_prominence import (
    resolve_phrase_prominence,
    resolve_caption_phrase_prominence,
    generate_phrase_candidates,
)

__all__ = [
    "resolve_phrase_prominence",
    "resolve_caption_phrase_prominence",
    "generate_phrase_candidates",
]
