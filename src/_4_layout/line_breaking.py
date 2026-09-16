"""Line breaking algorithms and constraints for Layer 4 layout."""

from __future__ import annotations

from typing import Callable, Sequence, TypeVar

T = TypeVar("T")


def chunk_by_word_limit(items: Sequence[T], max_words_per_line: int) -> list[list[T]]:
    """Partition items into chunks respecting max_words_per_line."""
    if max_words_per_line <= 0:
        return [list(items)]
    return [
        list(items[i : i + max_words_per_line])
        for i in range(0, len(items), max_words_per_line)
    ]


def wrap_items_by_width(
    items: Sequence[T],
    max_width: float,
    get_width: Callable[[T], float],
    space_width: float = 0.0,
) -> list[list[T]]:
    """Greedily wrap items into lines such that total width <= max_width.
    
    If a single item exceeds max_width, it occupies its own line.
    """
    if not items:
        return []

    lines: list[list[T]] = []
    current_line: list[T] = []
    current_line_width = 0.0

    for item in items:
        item_w = get_width(item)
        needed = item_w if not current_line else space_width + item_w

        if current_line and (current_line_width + needed > max_width):
            lines.append(current_line)
            current_line = [item]
            current_line_width = item_w
        else:
            current_line.append(item)
            current_line_width += needed

    if current_line:
        lines.append(current_line)

    return lines


def balance_two_lines(
    items: Sequence[T],
    get_width: Callable[[T], float],
    space_width: float = 0.0,
) -> tuple[list[T], list[T]]:
    """Split items into two balanced lines minimizing width difference."""
    if len(items) <= 1:
        return list(items), []

    best_split = 1
    best_diff = float("inf")

    total_w = sum(get_width(it) for it in items) + (len(items) - 1) * space_width

    accum_w = 0.0
    for split in range(1, len(items)):
        w1 = sum(get_width(it) for it in items[:split]) + (split - 1) * space_width
        w2 = sum(get_width(it) for it in items[split:]) + (len(items) - split - 1) * space_width
        diff = abs(w1 - w2)
        if diff < best_diff:
            best_diff = diff
            best_split = split

    return list(items[:best_split]), list(items[best_split:])
