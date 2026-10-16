"""One centred glowing line with an occasional script word (VEED glow script).

Every block is one centred row in the body face. Occasional blocks of two or
more words swap one word for the script face at about twice the body size, on the
same baseline: its first short adverb or quantifier ("all", "only", "just"),
as the reference does, else its most stressed spoken word (the shared speech
prominence scores), else its longest content word. Single-word blocks stay
plain. In portrait a line wider than the frame's text area wraps into two
balanced centred rows. Word objects, timing and segmentation never change.
"""
from dataclasses import replace
import re

from magic_hour_subtitles.core.models import ResolvedCaptionLine, ResolvedWordStyle
from ..semantics.phrase_prominence import clean_token
from ..typography.typography import FONT_REGISTRY

TEXT_COLOR = "#FFFFFF"
# Script word size in em of the body size: Pinyon's 't' rises about as far
# above the baseline as the reference's script ascenders (~1.15 body caps).
SCRIPT_SCALE = 2.
# Ink gap each side of the script word, in em of the body size (body words
# sit .14em apart): clear air so its hairlines never touch the body type.
SCRIPT_SPACE_EM = .25
# The reference lifts short adverbs and quantifiers, not the semantic keyword.
SCRIPT_WORDS = frozenset({
    "all", "only", "just", "sort", "kind", "very", "really", "never", "always", "still",
    "each", "every", "whole", "truly", "totally", "actually", "literally", "completely",
    "simply", "almost",
})
# Words that read badly as a lone flourish: articles, conjunctions, short
# prepositions and pronouns.
SCRIPT_REJECT = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "of", "to", "in", "on", "at", "by", "for",
    "as", "if", "so", "it", "its", "i", "me", "my", "we", "us", "he", "him", "she", "her",
    "they", "them", "you", "is", "was", "be", "am", "are", "do", "did", "um", "uh",
})
# Letters a script word may have: short enough to keep the line one line.
SCRIPT_LETTERS = (2, 9)
_WORD = re.compile(r"^[^\W\d_]+(?:'[^\W\d_]+)?$")


def script_word_index(texts, stress=()):
    """Index of the word set in script, or None.

    ``stress`` holds the block's per-word speech prominence scores (empty
    without audio evidence).
    """
    if len(texts) < 2:
        return None
    tokens = [clean_token(t) for t in texts]
    low, high = SCRIPT_LETTERS
    eligible = [i for i, t in enumerate(tokens)
                if _WORD.match(t) and low <= len(t) <= high and t not in SCRIPT_REJECT]
    preferred = [i for i in eligible if tokens[i] in SCRIPT_WORDS]
    if preferred:
        return preferred[0]
    if not eligible:
        return None
    if len(stress) == len(texts):
        return max(eligible, key=lambda i: (stress[i], -i))
    return max(eligible, key=lambda i: (len(tokens[i]), -i))


def compile_script_word_treatments(plans, template, word_prominence=(), *, style=None, layout=None,
                                   video_info=None):
    """Seal per-word roles and one centred row for every (held) block.

    ``word_prominence`` is the shared speech scorer's per-block rows (may be
    empty; then the longest content word stands in for stress). With
    measurement context, a portrait line too wide for the text area wraps
    into two balanced rows.
    """
    preset = template.preset
    body = str(FONT_REGISTRY[preset.primary_font].path)
    script = str(FONT_REGISTRY[preset.hero_font].path)
    result = []
    last_script_index, last_script_time = -3, float("-inf")
    for index, plan in enumerate(plans):
        count = len(plan.caption.words)
        plan = replace(plan, prominence_reasons=tuple(r for r in plan.prominence_reasons
                                                      if not r.startswith("script-word:")))
        row = word_prominence[index] if word_prominence and index < len(word_prominence) else ()
        stress = [item.score for item in row] if len(row) == count else ()
        pick = script_word_index([w.text for w in plan.caption.words], stress)
        # At most one in three blocks, at least three seconds apart.
        if pick is not None:
            if index-last_script_index < 3 or plan.caption.start-last_script_time < 3.:
                pick = None
            else:
                last_script_index, last_script_time = index, plan.caption.start
        roles = tuple(ResolvedWordStyle(script, SCRIPT_SCALE, TEXT_COLOR, space_em=SCRIPT_SPACE_EM) if i == pick
                      else ResolvedWordStyle(body, 1., TEXT_COLOR) for i in range(count))
        line = ResolvedCaptionLine(0, count, body, script if pick is not None else body, 1.,
                                   SCRIPT_SCALE if pick is not None else 1., TEXT_COLOR, TEXT_COLOR, "center")
        result.append(replace(plan, resolved_word_styles=roles, resolved_lines=(line,),
                              primary_span=() if pick is None else (pick,),
                              prominence_reasons=(*plan.prominence_reasons,
                                                  "script-word:resolved" if pick is not None
                                                  else "script-word:plain")))
    if style is not None and layout is not None and video_info is not None             and video_info.height > video_info.width:
        from magic_hour_subtitles._4_layout.layout import LayoutEngine
        from ..typography.typography import shadow_padding
        engine = LayoutEngine(video_info, style, layout, composition_policy=template.composition)
        budget = video_info.width - 2 * layout.margin_x - 2 * shadow_padding(style)
        for i, plan in enumerate(result):
            if engine.measure_dynamic_caption(plan)[0] - 2 * shadow_padding(style) > budget:
                result[i] = (_balanced_rows(plan, engine, budget)
                             or _balanced_rows(plan, engine, budget, SCRIPT_ROW_MAX_ROWS) or plan)
    return result


# A wrapped line prefers two rows; it may take a third so a wide script word
# can stand on its own row.
MAX_ROWS = 2
SCRIPT_ROW_MAX_ROWS = 3
# Extra space above a lower row holding the script word, in em of the body
# size, so its tall ascenders clear the descenders of the row above.
SCRIPT_ROW_GAP_EM = .35


def _balanced_rows(plan, engine, budget, max_rows=MAX_ROWS):
    """The line as balanced centred rows within ``budget`` px, or None.

    Rejects a row wider than the budget and, in blocks of three or more
    words, a row holding a single body word (the script word may stand alone).
    When the balanced split breaks a rule, the valid split with the fewest
    rows, then the narrowest widest row, is used instead. Fonts, sizes and
    timing never change.
    """
    from itertools import combinations
    from .balanced_row_treatments import balanced_width_rows
    single = engine._resolved_plan_engine(plan)
    tokens = single._dynamic_display_tokens(plan)
    widths = [single._dynamic_slot_width(t.text, plan, k) for k, t in enumerate(tokens)]
    words = list(enumerate(plan.caption.words))

    def row_width(a, b):
        return single._dynamic_line_width(words[a:b], plan, tokens)

    def valid(rows):
        return len(rows) <= max_rows and all(
            row_width(a, b) <= budget and not (len(tokens) >= 3 and b - a < 2 and a not in plan.primary_span)
            for a, b in rows)
    rows = balanced_width_rows(widths, single.space_width, [t.space_before for t in tokens],
                               budget, max_rows)
    if not valid(rows):
        cuts = [k for k in range(1, len(tokens)) if tokens[k].space_before]
        splits = [tuple(zip((0, *c), (*c, len(tokens)))) for n in range(1, max_rows)
                  for c in combinations(cuts, n)]
        rows = min((r for r in splits if valid(r)),
                   key=lambda r: (len(r), max(row_width(a, b) for a, b in r)), default=None)
        if rows is None:
            return None
    line = plan.resolved_lines[0]
    below = [any(k in plan.primary_span for k in range(a, b)) for a, b in rows]
    return replace(plan, resolved_lines=tuple(
        replace(line, word_start=a, word_end=b,
                gap_after_em=SCRIPT_ROW_GAP_EM if k < len(rows) - 1 and below[k + 1] else 0.)
        for k, (a, b) in enumerate(rows)))


def plan_script_word_face_side(plans, template, *, style, layout, video_info, analyses,
                               occupancy_track, safe_area, reading_line, measure):
    """Landscape: each block beside the speaker, else the centred reading line.

    Same evidence policy as Sara's face-side placement (shared fixed-composition
    planner: shot epochs, face clearance, occupancy exclusions; one confident
    face only). An epoch keeps one line when its widest block fits beside the
    face; otherwise every block wraps into two balanced centred rows within
    the pocket (three when the script word needs its own row), facing side
    first. Type never shrinks. An epoch that
    still does not fit keeps the frame-centred reading line (``reading_line``,
    index-aligned) and its one-line blocks. All words fade without travel, so no motion is reserved.
    """
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    from ..placement.placement import PlacementPlanner
    from ..typography.typography import shadow_padding
    from .anchor_word_treatments import _face_side_epochs, _single_confident_face
    planner = PlacementPlanner(video_info, layout, production=True, occupancy_track=occupancy_track,
                               face_side_only=True, safe_area=safe_area)
    rows_engine = LayoutEngine(video_info, style, layout, composition_policy=template.composition)
    candidates = list(plans)
    for indices, group in planner.fixed_face_side_epochs(plans, analyses):
        widest = (max(measure(plans[i])[0] for i in indices), max(measure(plans[i])[1] for i in indices))
        for which in ('facing', 'opposite'):
            sided = planner.face_side_group(group, which)
            if sided is None or planner.fixed_face_side_fits(group, widest, which):
                break
            budget = min(c['width'] for c in sided) - 2 * shadow_padding(style)
            wrapped = {i: (_balanced_rows(plans[i], rows_engine, budget)
                           or _balanced_rows(plans[i], rows_engine, budget, SCRIPT_ROW_MAX_ROWS))
                       for i in indices} if budget > 0 else {}
            if not wrapped or any(p is None for p in wrapped.values()):
                continue
            sizes = [measure(p) for p in wrapped.values()]
            if planner.fixed_face_side_fits(group, (max(w for w, _ in sizes), max(h for _, h in sizes)), which):
                for i, p in wrapped.items():
                    candidates[i] = p
                break
    face = planner.plan_fixed_face_side(candidates, analyses, [measure(p) for p in candidates])
    out_plans, out_placements = list(plans), list(reading_line)
    reasons = ['glow-script:reading-line'] * len(plans)
    for group in _face_side_epochs(face):
        why = next((('no-reliable-face' if not face[i].person_present else
                     'does-not-fit-beside-face' if not face[i].placement.name.startswith('FACE_') else
                     'degraded' if face[i].degraded else 'multiple-faces')
                    for i in group if not (face[i].placement.name.startswith('FACE_') and not face[i].degraded
                    and _single_confident_face(analyses, face[i].display_start, face[i].display_end))), None)
        for i in group:
            if why is None:
                out_plans[i], out_placements[i] = candidates[i], face[i]
                rows = len(candidates[i].resolved_lines)
                reasons[i] = 'glow-script:face-side' + (f':rows={rows}' if rows > 1 else '')
            else:
                reasons[i] = f'glow-script:reading-line:{why}'
    out_plans = [replace(p, prominence_reasons=(*p.prominence_reasons, r)) for p, r in zip(out_plans, reasons)]
    return out_plans, [replace(pl, caption_plan=p) for pl, p in zip(out_placements, out_plans)]
