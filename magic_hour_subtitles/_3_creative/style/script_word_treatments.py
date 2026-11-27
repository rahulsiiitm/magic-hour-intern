"""One centred glowing line with an occasional script word (VEED glow script).

Blocks use a centred body row and a script content word on the same baseline.
Shared keyword selection covers each two-phrase window when meaningful content
is available, prioritizing role and passion subjects. Speech prominence breaks
local ties; long words remain eligible and measured layout owns their fit.
Portrait lines wrap into balanced rows. Word objects, timing and segmentation
never change.
"""
from dataclasses import replace
import re

from magic_hour_subtitles.core.models import ResolvedCaptionLine, ResolvedWordStyle
from ..semantics.phrase_prominence import clean_token
from ..typography.typography import FONT_REGISTRY
from ..planning.caption_analysis import WEAK_EMPHASIS_WORDS, select_phrase_keywords

TEXT_COLOR = "#FFFFFF"
# Script word size in em of the body size: Pinyon's 't' rises about as far
# above the baseline as the reference's script ascenders (~1.15 body caps).
SCRIPT_SCALE = 2.
# Smaller accent sizes tried when a block has no verified placement.
SCRIPT_STEP_DOWN = (1.8, 1.6, 1.4)
# A portrait script word wider than the text area even when wrapped keeps
# stepping down, to body size at the smallest.
SCRIPT_BODY_STEP_DOWN = (1.2, 1.)
# Ink gap each side of the script word, in em of the body size (body words
# sit .14em apart): clear air so its hairlines never touch the body type.
SCRIPT_SPACE_EM = .25
# Words that read badly as a lone flourish: articles, conjunctions, short
# prepositions and pronouns.
SCRIPT_REJECT = frozenset({
    "a", "an", "the", "and", "or", "but", "nor", "of", "to", "in", "on", "at", "by", "for",
    "as", "if", "so", "it", "its", "i", "me", "my", "we", "us", "he", "him", "she", "her",
    "they", "them", "you", "is", "was", "be", "am", "are", "do", "did", "um", "uh",
})
# Long content words remain eligible; measured layout owns wrapping and fit.
SCRIPT_MIN_LETTERS = 2
_WORD = re.compile(r"^[^\W\d_]+(?:'[^\W\d_]+)?$")


def script_word_index(texts, stress=()):
    """Index of the word set in script, or None.

    ``stress`` holds the block's per-word speech prominence scores (empty
    without audio evidence).
    """
    if not texts:
        return None
    tokens = [clean_token(t) for t in texts]
    eligible = [i for i, t in enumerate(tokens)
                if _WORD.match(t) and len(t) >= SCRIPT_MIN_LETTERS and t not in SCRIPT_REJECT and t not in WEAK_EMPHASIS_WORDS]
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
    candidates = []
    for index, plan in enumerate(plans):
        texts = [w.text for w in plan.caption.words]
        row = word_prominence[index] if word_prominence and index < len(word_prominence) else ()
        stress = [item.score for item in row] if len(row) == len(texts) else ()
        pick = script_word_index(texts, stress)
        eligible = [k for k, text in enumerate(texts)
                    if _WORD.match(clean_token(text)) and len(clean_token(text)) >= SCRIPT_MIN_LETTERS
                    and clean_token(text) not in SCRIPT_REJECT | WEAK_EMPHASIS_WORDS]
        candidates.append(([pick] if pick is not None else []) + [k for k in eligible if k != pick])
    selected = select_phrase_keywords([p.caption for p in plans], candidates=candidates)
    for index, plan in enumerate(plans):
        count = len(plan.caption.words)
        plan = replace(plan, prominence_reasons=tuple(r for r in plan.prominence_reasons
                                                      if not r.startswith("script-word:")))
        pick = selected.get(index)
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
        padding = shadow_padding(style)
        budget = video_info.width - 2 * layout.margin_x - 2 * padding
        result = [_fit_portrait_line(plan, engine, budget, padding) for plan in result]
    return result


def _fit_portrait_line(plan, engine, budget, padding):
    """``plan`` within ``budget`` px: rows first, then a smaller script word.

    Left too wide, the final geometry gate would shrink the whole block, body
    words included. The script word keeps its emphasis as long as it can: down
    to 1.4em the block is wrapped, a body word alone on a row if needed, before
    the accent shrinks further. Only a block nothing can wrap stays as it is.
    """
    for scales in ((None, *SCRIPT_STEP_DOWN), SCRIPT_BODY_STEP_DOWN):
        # Balanced rows first; three long words may have no split without a
        # lone body word, which still reads better than a shrunken line.
        for lone_words in (False, True):
            for scale in scales:
                if scale is not None and not plan.primary_span:
                    break
                sized = plan if scale is None else _with_script_scale(plan, scale)
                if engine.measure_dynamic_caption(sized)[0] - 2 * padding <= budget:
                    return sized
                rows = (_balanced_rows(sized, engine, budget, MAX_ROWS, lone_words)
                        or _balanced_rows(sized, engine, budget, SCRIPT_ROW_MAX_ROWS, lone_words))
                if rows is not None:
                    return rows
    return plan


# A wrapped line prefers two rows; it may take a third so a wide script word
# can stand on its own row.
MAX_ROWS = 2
SCRIPT_ROW_MAX_ROWS = 3
# Extra space above a lower row holding the script word, in em of the body
# size, so its tall ascenders clear the descenders of the row above.
SCRIPT_ROW_GAP_EM = .35


def _balanced_rows(plan, engine, budget, max_rows=MAX_ROWS, lone_words=False):
    """The line as balanced centred rows within ``budget`` px, or None.

    Rejects a row wider than the budget and, in blocks of three or more
    words, a row holding a single body word (the script word may stand alone)
    unless ``lone_words`` allows it.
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
            row_width(a, b) <= budget
            and not (not lone_words and len(tokens) >= 3 and b - a < 2 and a not in plan.primary_span)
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


def _with_script_scale(plan, scale):
    """``plan`` with only its script accent resized to ``scale`` em."""
    if not plan.primary_span:
        return plan
    return replace(plan,
        resolved_word_styles=tuple(replace(role, scale=scale) if k in plan.primary_span else role
            for k, role in enumerate(plan.resolved_word_styles)),
        resolved_lines=tuple(replace(line, keyword_scale=scale) for line in plan.resolved_lines),
        prominence_reasons=(*plan.prominence_reasons, f'script-word:safe-fit:{scale:.1f}em'))


# A column beside full-height lettering may use a fourth row; body type never shrinks.
LETTERING_COLUMN_ROWS = 4


def _on_lettering(planner, context, placement):
    """Whether source lettering (cards, logos, credits) is under ``placement``."""
    return planner._face_side_violation({**context, 'frames': []}, placement) == 'occupancy'


def _clear_spot(planner, group, sizes, centre_x):
    """One centre line at ``centre_x`` for a shot, anywhere in the safe height.

    Returns every block's placement on the line nearest the lower band's
    centre that passes all face and lettering checks, or None.
    """
    from ..placement.placement import Placement
    context = group[0]
    low, high = context['safe_top'], context['safe_bottom']
    home = sum(context['emergency_band']) / 2
    step = max(2, round(.01 * planner.video.height))
    for cy in sorted(range(int(low), int(high) + 1, step), key=lambda y: (abs(y - home), y)):
        blocks = [Placement('bottom-center', round(centre_x - w / 2), round(cy - h / 2), w, h, 'center')
                  for w, h in sizes]
        if all(planner._face_side_violation(c, b) is None for c, b in zip(group, blocks)):
            return blocks
    return None


def _lettering_columns(planner, group):
    """(name, left, right) of the free columns beside the shot's lettering."""
    from magic_hour_subtitles._1_understanding.occupancy.track import CONFIDENCE_MEDIUM
    from ..placement.placement import READING_LINE_OCCUPANCY_CLEARANCE
    width = planner.video.width
    area = planner.safe_area
    left = round(width * area.left) if area else group[0]['safe_left']
    right = round(width * (1 - area.right)) if area else group[0]['safe_right']
    boxes = [r.rect for r in planner.occupancy_track.active(
        min(c['start'] for c in group), max(c['end'] for c in group))
        if r.confidence >= CONFIDENCE_MEDIUM and r.cls.value != 0]
    if not boxes:
        return []
    gap = READING_LINE_OCCUPANCY_CLEARANCE * width + 1
    return [('left', left, int(min(b[0] for b in boxes) * width - gap)),
            ('right', int(max(b[2] for b in boxes) * width + gap) + 1, right)]


def _move_off_lettering(planner, plans, placed, analyses, rows_engine, padding, measure):
    """Move a shot whose captions sit on source lettering, as one block.

    The shared lower line only searches the lower band, so a large title,
    quote or credit card there leaves it nowhere to go. The whole shot then
    takes one centre line anywhere in the safe height, else a narrower
    column beside the lettering; script accents may step down as in the
    face-side fit. Only a spot clear of lettering and faces is taken: weak
    lettering evidence must not push text onto a person. Other shots are
    unchanged and stay degraded.
    """
    plans, placed = list(plans), list(placed)
    if planner.occupancy_track is None:
        return plans, placed
    for indices, group in planner.fixed_face_side_epochs(plans, analyses):
        if not any(placed[i].degraded and _on_lettering(planner, c, placed[i].placement)
                   for i, c in zip(indices, group)):
            continue
        found = _lettering_free_layout(planner, group, [plans[i] for i in indices],
                                       rows_engine, padding, measure)
        if found is None:
            continue
        for i, plan, block in zip(indices, *found[:2]):
            plans[i] = plan
            placed[i] = replace(placed[i], caption_plan=plan, placement=block,
                                persistent_anchor=block.name, degraded=False,
                                fallback_reason=found[2],
                                change_reason=placed[i].change_reason.split(':')[0] + ':' + found[2])
    return plans, placed


def _lettering_free_layout(planner, group, plans, rows_engine, padding, measure):
    """(plans, placements, reason) clear of lettering and faces, or None."""
    centre = (group[0]['safe_left'] + group[0]['safe_right']) / 2
    options = [('clear-line', None, None)] + [
        (f'column-{name}', left, right) for name, left, right in _lettering_columns(planner, group)]
    for scale in (None, *SCRIPT_STEP_DOWN):
        sized = plans if scale is None else [_with_script_scale(p, scale) for p in plans]
        for name, left, right in options:
            wrapped, contexts, x = sized, group, centre
            if left is not None:
                budget = right - left - 2 * padding
                if budget <= 0:
                    continue
                wrapped = [_balanced_rows(p, rows_engine, budget)
                           or _balanced_rows(p, rows_engine, budget, LETTERING_COLUMN_ROWS) for p in sized]
                if any(p is None or measure(p)[0] > right - left for p in wrapped):
                    continue
                contexts = [{**c, 'safe_left': left, 'safe_right': right} for c in group]
                x = (left + right) / 2
            blocks = _clear_spot(planner, contexts, [measure(p) for p in wrapped], x)
            if blocks is not None:
                return wrapped, blocks, 'source-lettering:' + name
    return None


def _wrap_for_side(planner, group, plans, rows_engine, padding, measure):
    """``plans`` (by block index) fitting one side of the held face, or None.

    Tries the facing side, then the opposite one, each as they are and then
    wrapped into rows within that pocket.
    """
    def fits(candidate, which):
        sizes = [measure(p) for p in candidate.values()]
        return planner.fixed_face_side_fits(group, (max(w for w, _ in sizes), max(h for _, h in sizes)), which)

    for which in ('facing', 'opposite'):
        sided = planner.face_side_group(group, which)
        if sided is None:
            return None
        if fits(plans, which):
            return plans
        budget = min(c['width'] for c in sided) - 2 * padding
        wrapped = {i: (_balanced_rows(p, rows_engine, budget)
                       or _balanced_rows(p, rows_engine, budget, SCRIPT_ROW_MAX_ROWS))
                   for i, p in plans.items()} if budget > 0 else {}
        if wrapped and all(p is not None for p in wrapped.values()) and fits(wrapped, which):
            return wrapped
    return None


def plan_script_word_face_side(plans, template, *, style, layout, video_info, analyses,
                               occupancy_track, safe_area, reading_line, measure):
    """Each block beside the speaker, else a verified safe placement.

    Same evidence policy as Sara's face-side placement (shared fixed-composition
    planner: shot epochs, face clearance, occupancy exclusions; one confident
    face only). Each block keeps one line when it fits beside the
    face; otherwise it wraps into two balanced centred rows within
    the pocket (three when the script word needs its own row), facing side
    first. Type never shrinks. Blocks that still do not fit use the shared
    planner's safe fallback. All words fade without travel, so no motion is reserved.
    """
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    from ..placement.placement import PlacementPlanner
    from ..typography.typography import shadow_padding
    planner = PlacementPlanner(video_info, layout, production=True, occupancy_track=occupancy_track,
                               face_side_only=True, safe_area=safe_area,
                               shot_hold=template.face_side_shot_hold,
                               portrait_person_rescue=template.portrait_person_rescue)
    rows_engine = LayoutEngine(video_info, style, layout, composition_policy=template.composition)
    candidates = list(plans)
    contexts = {i: [context] for indices, group in planner.fixed_face_side_epochs(plans, analyses)
                for i, context in zip(indices, group)}
    # A held shot takes one side, so its rows are wrapped for the shot as a whole.
    units = ([(indices, group) for indices, group in planner.fixed_face_side_epochs(plans, analyses)]
             if planner.shot_hold == 'fixed' else [([i], group) for i, group in contexts.items()])
    for indices, group in units:
        # A held shot would otherwise lose its side to one long script word.
        scales = (None, *SCRIPT_STEP_DOWN) if planner.shot_hold == 'fixed' else (None,)
        for scale in scales:
            sized = {i: plans[i] if scale is None else _with_script_scale(plans[i], scale) for i in indices}
            side = _wrap_for_side(planner, group, sized, rows_engine, shadow_padding(style), measure)
            if side is not None:
                for i, p in side.items():
                    candidates[i] = p
                break
    face = planner.plan_fixed_face_side(candidates, analyses, [measure(p) for p in candidates])
    # A long accent must not turn an otherwise safe caption into an overlap.
    # Reduce only its 2em flourish, bounded above the unchanged body size, and
    # accept a trial only when the existing placement verifier approves it.
    for i in range(len(candidates)):
        if not face[i].degraded or not candidates[i].primary_span:
            continue
        original = candidates[i]
        verified_fallback = None
        for scale in SCRIPT_STEP_DOWN:
            fitted = _with_script_scale(original, scale)
            options = []
            for which in ('facing', 'opposite'):
                sided = planner.face_side_group(contexts[i], which)
                budget = sided[0]['width'] - 2 * shadow_padding(style) if sided else 0.
                wrapped = _balanced_rows(fitted, rows_engine, budget, SCRIPT_ROW_MAX_ROWS) if budget > 0 else None
                if wrapped is not None:
                    options.append(wrapped)
            options.append(fitted)
            for option in options:
                trial = [*candidates[:i], option, *candidates[i+1:]]
                placed = planner.plan_fixed_face_side(trial, analyses, [measure(p) for p in trial])
                if not placed[i].degraded and placed[i].placement.name.startswith('FACE_'):
                    candidates, face = trial, placed
                    break
                if not placed[i].degraded and verified_fallback is None:
                    verified_fallback = trial, placed
            if not face[i].degraded:
                break
        if face[i].degraded and verified_fallback is not None:
            candidates, face = verified_fallback
    candidates, face = _move_off_lettering(planner, candidates, face, analyses, rows_engine,
                                           shadow_padding(style), measure)
    # The shared planner returns a verified safe fallback when a side does
    # not fit. Never put a failed side candidate back over the person's face.
    out_plans, out_placements = list(candidates), list(face)
    for i, placed in enumerate(face):
        if placed.placement.name.startswith('FACE_') and not placed.degraded:
            reason = 'glow-script:face-side'
        else:
            reason = 'glow-script:safe-fallback:' + (placed.fallback_reason or 'no-face-side-fit')
        out_plans[i] = replace(out_plans[i], prominence_reasons=(*out_plans[i].prominence_reasons, reason))
        out_placements[i] = replace(placed, caption_plan=out_plans[i])
    return out_plans, out_placements
