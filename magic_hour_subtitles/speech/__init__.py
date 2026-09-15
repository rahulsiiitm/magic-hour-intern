"""Speech analysis contracts used by caption planning."""

from .prominence import (
    WordProminence,
    WordProsody,
    analyze_word_prominence,
    apply_word_prominence,
    select_caption_prominence,
)

__all__ = [
    "WordProminence",
    "WordProsody",
    "analyze_word_prominence",
    "apply_word_prominence",
    "select_caption_prominence",
]
