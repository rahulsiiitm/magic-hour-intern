"""Ordered row grammar shared by authored and deterministic caption treatments."""


def group_caption_rows(words: tuple[int, ...], heroes: tuple[int, ...], composition: str):
    if composition == 'vertical_build':
        return tuple((i,) for i in words)
    if composition in ('support_hero_stack', 'hero_sandwich') and heroes:
        return tuple(row for row in (tuple(i for i in words if i < heroes[0]),
                                    tuple(i for i in words if heroes[0] <= i <= heroes[-1]),
                                    tuple(i for i in words if i > heroes[-1])) if row)
    if composition == 'asymmetric_stack':
        split = words.index(heroes[0]) if heroes and heroes[0] != words[0] else max(1, len(words)//2)
        return words[:split], words[split:]
    return (words,)


def flex_rows(widths, max_width, gap=0.):
    """Greedy flex-wrap rows of item ``widths`` (index pairs)."""
    rows, start, used = [], 0, 0.
    for i, width in enumerate(widths):
        if i > start and used + gap + width > max_width:
            rows.append((start, i))
            start, used = i, width
        else:
            used += (gap if i > start else 0.) + width
    if widths:
        rows.append((start, len(widths)))
    return rows
