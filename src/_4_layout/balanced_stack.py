"""Measured ordered row grouping and one scale for a bounded text block."""
from dataclasses import replace
from math import inf

from src.core.models import ResolvedCaptionLine, ResolvedWordStyle


def balanced_rows(widths, spaces, max_rows=4):
    """Minimize measured row-width variance with a bounded depth preference.

    Dynamic programming preserves word order and cannot split a word or start
    a row with an attached punctuation token. No semantic or category inputs.
    """
    n = len(widths)
    if not n:
        return ()
    desired = min(max_rows, n)
    best = (inf, ())
    for depth in range(1 if n == 1 else 2, desired+1):
        target = (sum(widths)+sum(spaces))/depth
        table = {(0,0): (0., ())}
        for row in range(1,depth+1):
            for end in range(row,n+1):
                choices = []
                for start in range(row-1,end):
                    if (row-1,start) not in table or (start and not spaces[start]):
                        continue
                    width = sum(widths[start:end])+sum(spaces[start+1:end])
                    cost, rows = table[row-1,start]
                    choices.append((cost+((width-target)/max(1.,target))**2,
                                    (*rows,tuple(range(start,end)))))
                if choices:
                    table[row,end] = min(choices)
        if (depth,n) in table:
            cost, rows = table[depth,n]
            measured = [sum(widths[r[0]:r[-1]+1])+sum(spaces[r[0]+1:r[-1]+1]) for r in rows]
            # Avoid a wide header sitting on tiny lower rows when an ordered
            # split can instead put the long word inside the column.
            header_penalty = max(0.,measured[0]/max(1.,max(measured[1:],default=measured[0]))-1.8)**2
            candidate = (3*cost/depth + .25*(desired-depth)**2 + header_penalty, rows)
            best = min(best,candidate)
    # Attached tokens can leave fewer legal boundaries than the desired depth.
    return best[1] or (tuple(range(n)),)


def measure_balanced_stack(plan, video, style, layout, composition, *, scale=1., max_height_ratio=1.):
    """Resolve rows and uniform scale using the production measurement authority.

    Returns existing compiled row/word primitives. Final placement, effect ink
    containment and safety approval still belong to the normal execution path.
    """
    from src._4_layout.layout import LayoutEngine
    from src._3_creative.typography.display_text import format_display_tokens
    from src._3_creative.typography.typography import measure_word, shadow_padding
    from src.core.models import FontRole

    engine = LayoutEngine(video,style,layout,composition_policy=composition)
    tokens = format_display_tokens([w.text for w in plan.caption.words],uppercase=style.uppercase)
    runs = [measure_word(engine.style,t.text,FontRole.PRIMARY,scale) for t in tokens]
    rows = balanced_rows([r.width for r in runs],
                         [engine.space_width if i and t.space_before else 0. for i,t in enumerate(tokens)],
                         max_rows=min(4,layout.max_lines))
    path = engine.style.font_path
    color = engine.style.font_color
    lines = tuple(ResolvedCaptionLine(r[0],r[-1]+1,path,path,scale,scale,color,color,'center') for r in rows)
    roles = tuple(ResolvedWordStyle(path,scale,color) for _ in tokens)
    authored = replace(plan,resolved_lines=lines,resolved_word_styles=roles)
    width,height = engine.measure_dynamic_caption(authored)
    padding = 2*shadow_padding(engine.style)
    factor = min(1., (engine.area_width-padding)/max(1.,width),
                 (min(video.height*max_height_ratio,video.height-2*layout.margin_y)-padding)/max(1.,height))
    fitted = max(.01,scale*factor)
    return (tuple(replace(r,primary_scale=fitted,keyword_scale=fitted) for r in lines),
            tuple(replace(r,scale=fitted) for r in roles))
