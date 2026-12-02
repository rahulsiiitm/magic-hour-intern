"""Hush: small glowing groups beside the face and script accents.

Recreates a podcast edit's caption style: groups of up to two tightly
tracked lowercase words in a soft white bloom, left-aligned beside the
speaker. Every few seconds the last content word or two of a sentence or
clause is set in handwriting. Word objects,
timing and segmentation never change; roles are sealed per word.
"""
from dataclasses import replace
from math import ceil, cos, pi
import re

from magic_hour_subtitles.core.models import ResolvedCaptionLine, ResolvedWordStyle
from ..planning.caption_analysis import WEAK_EMPHASIS_WORDS
from ..semantics.phrase_prominence import clean_token
from ..typography.typography import FONT_REGISTRY
from .script_word_treatments import SCRIPT_REJECT

TEXT_COLOR = "#FFFFFF"
# Measured on the 640x360 reference: body text at 33 px (Figtree Medium)
# (x-height 18 px, matched by Figtree at 9.9% of the height; "worse things" 182 px wide);
# Script accents in Damion (the reference's monoline script with an
# epsilon e): "mentality" 173 px and "large numbers?" 228 px wide; Damion
# matches one at 1.40x and the other at 1.11x, so 1.25x splits the difference.
SCRIPT_SCALE = 1.25
# Glow fitted frame by frame to the reference's dark opening shot (0-2.3 s;
# background its own text-free frame at 1.6 s; brightness 1.5-4 px and
# 8-25 px from the letters at its 360p). At rest a faint tight halo (about
# 20 against 9): glow 65. Each new word flashes: full bloom for three frames
# (about 95 / 45; glow 480), then a three-frame fall to about 375 (the
# reference's 84/43, 71/38, 58/31), where the reference drops to rest in one
# frame; here a three-frame cosine ease finishes instead (Rahul 2026-12-01:
# a one-frame drop felt abrupt). About 0.3 s in all; while words keep
# coming, each new one starts its own flash and earlier ones keep their
# course.
GLOW_REST_ALPHA = 65
GLOW_SCRIPT_REST_ALPHA = 65
GLOW_FLASH_PEAK_ALPHA = 480
GLOW_FLASH_END_ALPHA = 375
GLOW_FLASH_HOLD_SECONDS = .1
GLOW_FLASH_SECONDS = .1
GLOW_FLASH_FADE_SECONDS = .1
# A script accent: the last one or two content words of a group that ends a
# sentence or clause, or (unpunctuated speech) ends in a long content word;
# at least this far apart.
SCRIPT_MIN_GAP_SECONDS = 8.
SCRIPT_UNPUNCTUATED_MIN_LETTERS = 6
# A group shown across a cut must spend this long on each side to count.
STRADDLE_MIN_SECONDS = .1
# A shot too narrow beside the face steps its whole text down, at most 20%.
SHOT_SCALE_STEPS = (.95, .9, .85, .8)
# When even that fails, only the shot's widest groups shrink, one at a time,
# down to 60% (Figtree 5.9% of the height, above the 4.5% reading floor),
# for at most a tenth of the shot's groups: one long word must not send a
# long shot's every group to the lower line.
OUTLIER_SCALE_STEPS = (.9, .8, .7, .6)
OUTLIER_MAX_SHARE = .1
SCRIPT_MAX_WORDS = 2
SCRIPT_MIN_LETTERS = 4
_SENTENCE_END = (".", "?", "!", "…")
_WORD = re.compile(r"^[^\W\d_]+(?:'[^\W\d_]+)?$")


def _ends_sentence(plan) -> bool:
    words = [w.text.strip() for w in plan.caption.words if w.text.strip()]
    return bool(words) and words[-1].rstrip("\"'”’").endswith(_SENTENCE_END)


def _ends_clause(plan) -> bool:
    words = [w.text.strip() for w in plan.caption.words if w.text.strip()]
    return bool(words) and words[-1].rstrip("\"'”’").endswith((*_SENTENCE_END, ",", ";", ":"))


def _trailing_content(plan) -> tuple[int, ...]:
    """Indices of the group's last one or two content words (an unbroken tail)."""
    tail = []
    for i in range(len(plan.caption.words) - 1, -1, -1):
        if not _content(clean_token(plan.caption.words[i].text)) or len(tail) == SCRIPT_MAX_WORDS:
            break
        tail.insert(0, i)
    return tuple(tail)


def _is_question(plan) -> bool:
    words = [w.text.strip() for w in plan.caption.words if w.text.strip()]
    return bool(words) and words[-1].rstrip("\"'”’").endswith("?")


def _content(token: str) -> bool:
    return (bool(_WORD.match(token)) and token not in SCRIPT_REJECT
            and token not in WEAK_EMPHASIS_WORDS)


def _stress(row, count):
    return [item.score for item in row] if row and len(row) == count else [0.] * count


def _pick_spaced(candidates, gap):
    """Greedy picks by (score desc, start asc), at least ``gap`` seconds apart."""
    chosen = []
    for score, start, end, item in sorted(candidates, key=lambda c: (-c[0], c[1])):
        if all(start - e >= gap or s - end >= gap for s, e, _ in chosen):
            chosen.append((start, end, item))
    return [item for _, _, item in sorted(chosen, key=lambda c: c[0])]


def select_script_blocks(plans, word_prominence=()) -> dict[int, tuple[int, ...]]:
    """Script accents: block index -> the word indices set in script.

    A block that ends a sentence or clause gives its last one or two content
    words ("your *mentality*", "*large numbers?*"); the longest word must
    have ``SCRIPT_MIN_LETTERS`` letters. Transcripts of rambling speech often
    lack punctuation, so a block ending in a content word of at least
    ``SCRIPT_UNPUNCTUATED_MIN_LETTERS`` letters also qualifies ("in
    *manifestation*"). Questions first, then sentence and clause ends, then
    stronger stress and longer words; picks are at least
    ``SCRIPT_MIN_GAP_SECONDS`` apart.
    """
    candidates = []
    for i, plan in enumerate(plans):
        span = _trailing_content(plan)
        tokens = [clean_token(plan.caption.words[k].text) for k in span]
        if not span or max(map(len, tokens)) < SCRIPT_MIN_LETTERS:
            continue
        clause = _ends_clause(plan)
        if not clause and len(tokens[-1]) < SCRIPT_UNPUNCTUATED_MIN_LETTERS:
            continue
        row = word_prominence[i] if i < len(word_prominence) else ()
        stress = _stress(row, len(plan.caption.words))
        score = (max(stress[k] for k in span) + max(map(len, tokens)) / 10
                 + (1.5 if _is_question(plan) else 1. if _ends_sentence(plan) else .5 if clause else 0.))
        candidates.append((score, plan.caption.start, plan.caption.end, (i, span)))
    return dict(_pick_spaced(candidates, SCRIPT_MIN_GAP_SECONDS))


def _row_ranges(texts, limit):
    """One row, or two balanced rows when a multi-word group is over ``limit`` characters.

    Segmentation keeps groups within the limit; a longer group (direct
    planning, replayed inputs) splits at the word boundary nearest half its
    characters instead of overflowing the frame.
    """
    count = len(texts)
    if count < 2 or limit is None or len(" ".join(texts)) <= limit:
        return [(0, count)]
    half = len(" ".join(texts)) / 2
    cut = min(range(1, count), key=lambda k: abs(len(" ".join(texts[:k])) - half))
    return [(0, cut), (cut, count)]


def compile_hush_treatments(plans, template, word_prominence=()):
    """Seal every (held) block's roles: plain or script accent.

    Each block is one left-aligned line. Script blocks carry all their words
    as the primary span (the stronger highlight bloom). Reasons record
    ``hush:script`` or ``hush:plain``.
    """
    preset = template.preset
    body = str(FONT_REGISTRY[preset.primary_font].path)
    script = str(FONT_REGISTRY[preset.hero_font].path)
    prominence = list(word_prominence or ())
    script_spans = select_script_blocks(plans, prominence)
    limit = template.clause_char_limits[1] if template.clause_char_limits else None
    result = []
    for i, plan in enumerate(plans):
        count = len(plan.caption.words)
        reasons = tuple(r for r in plan.prominence_reasons if not r.startswith("hush:"))
        span = script_spans.get(i, ())
        reason = "hush:script" if span else "hush:plain"
        roles = tuple(ResolvedWordStyle(script, SCRIPT_SCALE, TEXT_COLOR) if k in span
                      else ResolvedWordStyle(body, 1., TEXT_COLOR) for k in range(count))
        lines = tuple(ResolvedCaptionLine(a, b, body, script if span else body, 1.,
                                          SCRIPT_SCALE if span else 1., TEXT_COLOR, TEXT_COLOR, "left")
                      for a, b in _row_ranges([w.text for w in plan.caption.words], limit))
        result.append(replace(plan, resolved_word_styles=roles, resolved_lines=lines,
                              primary_span=span, prominence_reasons=(*reasons, reason)))
    return result


def _two_rows(plan):
    """``plan`` as two left-aligned rows split near half its characters (None if one word)."""
    texts = [w.text for w in plan.caption.words]
    ranges = _row_ranges(texts, 0)
    if len(ranges) < 2:
        return None
    line = plan.resolved_lines[0]
    return replace(plan, resolved_lines=tuple(replace(line, word_start=a, word_end=b) for a, b in ranges))


def _without_script(plan):
    """``plan`` with its script accent set back in the body face (reason ``hush:script-dropped``)."""
    body = plan.resolved_lines[0].primary_font_path
    roles = tuple(replace(r, font_path=body, scale=1.) for r in plan.resolved_word_styles)
    lines = tuple(replace(line, keyword_font_path=body, keyword_scale=1.) for line in plan.resolved_lines)
    reasons = tuple('hush:script-dropped' if r == 'hush:script' else r for r in plan.prominence_reasons)
    return replace(plan, resolved_word_styles=roles, resolved_lines=lines, primary_span=(),
                   prominence_reasons=reasons)


def _scaled(plan, factor, reason='hush:shot-scale'):
    """``plan`` with every word and line ``factor`` times its size (reason ``<reason>:<factor>``)."""
    roles = tuple(replace(r, scale=r.scale * factor) for r in plan.resolved_word_styles)
    lines = tuple(replace(line, primary_scale=line.primary_scale * factor,
                          keyword_scale=line.keyword_scale * factor) for line in plan.resolved_lines)
    return replace(plan, resolved_word_styles=roles, resolved_lines=lines,
                   prominence_reasons=(*plan.prominence_reasons, f'{reason}:{factor:.2f}'))


def shrink_outliers(plans, indices, measure, fits):
    """The shot's groups with only its widest ones made smaller until ``fits``; None if that fails.

    Widest group first: one line of several words first wraps into two rows
    (``hush:two-rows``), then steps through ``OUTLIER_SCALE_STEPS`` alone
    (``hush:group-scale:<factor>``). At most ``OUTLIER_MAX_SHARE`` of the
    shot's groups (at least one) may shrink. ``fits`` takes {index: (width, height)}.
    """
    trial = {i: plans[i] for i in indices}
    sizes = {i: measure(p) for i, p in trial.items()}
    limit = max(1, int(OUTLIER_MAX_SHARE * len(indices)))
    steps = {}  # index -> (unscaled plan, next step)
    while not fits(sizes):
        i = max(indices, key=lambda k: (sizes[k][0], -k))
        plan = trial[i]
        if i not in steps:
            if len(plan.resolved_lines) == 1 and (wrapped := _two_rows(plan)) is not None:
                plan = replace(wrapped, prominence_reasons=(*wrapped.prominence_reasons, 'hush:two-rows'))
                trial[i], sizes[i] = plan, measure(plan)
                steps[i] = (plan, 0)
                continue
            steps[i] = (plan, 0)
        base, step = steps[i]
        if step >= len(OUTLIER_SCALE_STEPS):
            return None
        if step == 0 and sum(1 for k, (_, n) in steps.items() if n > 0) >= limit:
            return None
        trial[i] = _scaled(base, OUTLIER_SCALE_STEPS[step], 'hush:group-scale')
        sizes[i] = measure(trial[i])
        steps[i] = (base, step + 1)
    return trial


def plan_hush_face_side(plans, template, *, style, layout, video_info, analyses,
                        occupancy_track, safe_area, reading_line, measure):
    """One position per shot beside the speaker, every group from one left edge.

    The shared fixed-composition planner (shot epochs, face clearance,
    occupancy exclusions, one confident face, one side per shot) reserves the
    shot's largest group beside the face. When that does not fit, the shot's
    widest groups wrap into two left-aligned rows, widest first, until the
    whole shot fits one side, then steps the whole shot's size down (at most
    20%, ``hush:shot-scale:<factor>``), then sets too-wide script accents back
    in the body face, widest first, then shrinks only its widest groups
    (``shrink_outliers``); a shot that still does not fit keeps the
    planner's one verified shot line. Every group of a shot then shares the
    reserved box's top-left corner (as Ezra's rows), so the text never moves
    within a shot and words build out to the right.
    """
    from ..placement.placement import PlacementPlanner
    planner = PlacementPlanner(video_info, layout, production=True, occupancy_track=occupancy_track,
                               face_side_only=True, safe_area=safe_area,
                               shot_hold=template.face_side_shot_hold,
                               portrait_person_rescue=template.portrait_person_rescue)
    planner.comparable_faces_only = True
    plans = list(plans)
    epochs = planner.fixed_face_side_epochs(plans, analyses)
    def fit_shot(indices, group):
        """Wrap the shot's widest groups into two rows until it fits; True if it does."""
        sizes = {i: measure(plans[i]) for i in indices}

        def fits(table):
            maximum = (max(w for w, _ in table.values()), max(h for _, h in table.values()))
            return any(planner.fixed_face_side_fits(group, maximum, which) for which in ('facing', 'opposite'))

        if fits(sizes):
            return True
        trial, trial_sizes = dict(), dict(sizes)
        for i in sorted(indices, key=lambda k: -sizes[k][0]):
            wrapped = _two_rows(plans[i]) if len(plans[i].resolved_lines) == 1 else None
            if wrapped is None:
                continue
            trial[i] = wrapped
            trial_sizes[i] = measure(wrapped)
            if fits(trial_sizes):
                for k, p in trial.items():
                    plans[k] = replace(p, prominence_reasons=(*p.prominence_reasons, 'hush:two-rows'))
                return True
        return False

    for indices, group in epochs:
        if fit_shot(indices, group):
            continue
        # Too wide even wrapped (a long word beside a close face): the whole
        # shot steps down in size together, never below SHOT_SCALE_STEPS[-1],
        # so its groups stay beside the face at one steady size; only then do
        # too-wide script accents go back to the body face, widest first.
        original = {i: plans[i] for i in indices}
        for factor in SHOT_SCALE_STEPS:
            for i in indices:
                plans[i] = _scaled(original[i], factor)
            if fit_shot(indices, group):
                break
        else:
            for i in indices:
                plans[i] = original[i]
            accents = sorted((i for i in indices if 'hush:script' in plans[i].prominence_reasons),
                             key=lambda k: -measure(plans[k])[0])
            fitted = False
            for i in accents:
                plans[i] = _without_script(plans[i])
                if fit_shot(indices, group):
                    fitted = True
                    break
            if not fitted:
                # Still too wide: shrink only the widest groups, at full size
                # first, then at each shot step, so the shot keeps one place
                # beside the face.
                def fits(table):
                    maximum = (max(w for w, _ in table.values()), max(h for _, h in table.values()))
                    return any(planner.fixed_face_side_fits(group, maximum, which)
                               for which in ('facing', 'opposite'))
                current = {i: plans[i] for i in indices}
                for factor in (1., *SHOT_SCALE_STEPS):
                    base = current if factor == 1. else {i: _scaled(p, factor) for i, p in current.items()}
                    shrunk = shrink_outliers(base, indices, measure, fits)
                    if shrunk is not None:
                        for i, p in shrunk.items():
                            plans[i] = p
                        break
    placed = list(planner.plan_fixed_face_side(plans, analyses, [measure(p) for p in plans]))
    beside = [p.placement.name.startswith('FACE_') and not p.degraded for p in placed]
    for indices, _group in planner.fixed_face_side_epochs(plans, analyses):
        names = {placed[i].placement.name for i in indices}
        if len(names) != 1:
            continue
        top = min(placed[i].placement.y for i in indices)
        if next(iter(names)).startswith('FACE_'):
            left = min(placed[i].placement.x for i in indices)
            for i in indices:
                placed[i] = replace(placed[i], placement=replace(placed[i].placement, x=left, y=top))
        else:
            # The centred line keeps one top too: boxes differ in height
            # (descenders, script), and centring each would bounce the line.
            for i in indices:
                placed[i] = replace(placed[i], placement=replace(placed[i].placement, y=top))
    # A group still shown across a shot cut (speech running over it) was
    # checked only against its own shot. Check it against every frame it is
    # shown over; if it covers a face there, take the neighbouring shot's
    # position or the verified fallback line when that covers clearly less
    # face on average over those frames, recorded as hush:cut-straddle.
    from ..placement.placement import FACE_GRAZE_SHARE
    cuts = [f.timestamp for f in analyses if getattr(f, 'scene_cut', False)]

    def covered(placement, frames):
        # Average over every frame shown: a moment before the cut must not
        # outweigh the whole shot after it.
        return planner._face_coverage(placement, frames)

    for i, p in enumerate(placed):
        start, end = p.display_start, p.display_end
        # Only a real straddle: shown at least STRADDLE_MIN_SECONDS on both
        # sides (a display ending a frame past a cut is not one).
        if start is None or end is None or not any(
                start + STRADDLE_MIN_SECONDS < c < end - STRADDLE_MIN_SECONDS for c in cuts):
            continue
        frames = [f for f in analyses if start <= f.timestamp < end]
        if covered(p.placement, frames) <= FACE_GRAZE_SHARE:
            continue
        options = [replace(p.placement, x=placed[k].placement.x, y=placed[k].placement.y)
                   for k in (i - 1, i + 1) if 0 <= k < len(placed)
                   and (placed[k].placement.x, placed[k].placement.y) != (p.placement.x, p.placement.y)]
        if reading_line is not None and i < len(reading_line):
            fallback = reading_line[i].placement
            options.append(replace(p.placement, name=fallback.name, x=fallback.x, y=fallback.y))
        best = min(options, key=lambda o: covered(o, frames), default=None)
        if best is not None and covered(best, frames) < covered(p.placement, frames) - FACE_GRAZE_SHARE:
            placed[i] = replace(p, placement=best)
            beside[i] = best.name.startswith('FACE_')
            plans[i] = replace(plans[i], prominence_reasons=(*plans[i].prominence_reasons, 'hush:cut-straddle'))
    # Off the face side (portrait, B-roll) the line is centred, not
    # left-aligned: the left edge only matters next to a face.
    for i, side in enumerate(beside):
        if not side:
            plans[i] = replace(plans[i], resolved_lines=tuple(
                replace(line, alignment='center') for line in plans[i].resolved_lines))
    out_plans, out_placements = list(plans), list(placed)
    for i, p in enumerate(placed):
        reason = 'hush:face-side' if beside[i] else 'hush:safe-fallback:' + (p.fallback_reason or 'no-face-side-fit')
        out_plans[i] = replace(out_plans[i], prominence_reasons=(*out_plans[i].prominence_reasons, reason))
        out_placements[i] = replace(out_placements[i], caption_plan=out_plans[i])
    return out_plans, out_placements


def _flash_alpha(age, rest):
    """Glow alpha ``age`` seconds after a word's reveal."""
    if age < -1e-6 or age >= GLOW_FLASH_HOLD_SECONDS + GLOW_FLASH_SECONDS + GLOW_FLASH_FADE_SECONDS - 1e-6:
        return rest
    if age < GLOW_FLASH_HOLD_SECONDS - 1e-6:
        return GLOW_FLASH_PEAK_ALPHA
    age -= GLOW_FLASH_HOLD_SECONDS
    if age < GLOW_FLASH_SECONDS - 1e-6:
        return GLOW_FLASH_PEAK_ALPHA - (GLOW_FLASH_PEAK_ALPHA - GLOW_FLASH_END_ALPHA) * (age + 1 / 30) / GLOW_FLASH_SECONDS
    x = (age - GLOW_FLASH_SECONDS + 1 / 30) / GLOW_FLASH_FADE_SECONDS
    return rest + (GLOW_FLASH_END_ALPHA - rest) * (1 + cos(pi * x)) / 2


def apply_glow_flash(states, style, fps):
    """Each word flashes a wide bloom as it appears, then rests in its tight halo.

    From its reveal a word holds ``GLOW_FLASH_PEAK_ALPHA`` (the renderer's
    wide bloom) for ``GLOW_FLASH_HOLD_SECONDS``, falls linearly to
    ``GLOW_FLASH_END_ALPHA`` over ``GLOW_FLASH_SECONDS``, then eases out over ``GLOW_FLASH_FADE_SECONDS``
    to its rest (``GLOW_REST_ALPHA``, script accents
    ``GLOW_SCRIPT_REST_ALPHA``), with no step. States
    overlapping a flash are split at frame steps. Timing, positions and
    opacity are unchanged.
    """
    from magic_hour_subtitles.core.models import FontRole
    frame = 1 / max(1., min(30., fps))
    total = GLOW_FLASH_HOLD_SECONDS + GLOW_FLASH_SECONDS + GLOW_FLASH_FADE_SECONDS
    steps = max(1, ceil(total / frame - 1e-6))

    def rest(word):
        return (GLOW_SCRIPT_REST_ALPHA if word.font_role in (FontRole.HIGHLIGHT, FontRole.NUMERIC)
                else GLOW_REST_ALPHA)

    result = []
    for state in states:
        reveals = sorted({w.visual_reveal_time for w in state.rendered_words
                          if w.text and state.start - total < w.visual_reveal_time < state.end})
        cuts = {state.start, state.end}
        for reveal in reveals:
            cuts |= {reveal + k * frame for k in range(steps + 1)}
        merged = [state.start]
        for c in sorted(c for c in cuts if state.start < c < state.end):
            if c - merged[-1] > 1e-6 and state.end - c > 1e-6:
                merged.append(c)
        cuts = [*merged, state.end]
        for start, end in zip(cuts, cuts[1:]):
            words = []
            for word in state.rendered_words:
                if word.text:
                    age = start - word.visual_reveal_time
                    alpha = _flash_alpha(age, rest(word))
                    word = replace(word, resolved_glow_alpha=round(alpha))
                words.append(word)
            result.append(replace(state, start=start, end=end, rendered_words=words))
    return result
