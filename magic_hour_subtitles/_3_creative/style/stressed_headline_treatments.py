"""Moderate stressed display headlines above sturdy support, with calm spoken reveals.

About one block in three carries a headline: the strongest stressed blocks
whose headline is a content word, kept apart by a block interval and a minimum
gap in seconds so a giant word never swaps in on consecutive blocks. Other
blocks stay support-only. Word objects and timestamps are preserved.
"""
from dataclasses import replace

from magic_hour_subtitles.core.models import Caption, ResolvedCaptionLine, ResolvedWordStyle
from ..typography.display_text import keeps_proper_case, sentence_start_flags
from ..typography.typography import FONT_REGISTRY
from ..palette.palette_registry import resolve_palette
from ..semantics.acoustic_phrase_stress import PUNCH_MIN_DISPLAY_SECONDS
from ..semantics.phrase_prominence import clean_token, STOPWORDS
from .redline_treatments import select_hero_blocks

# Relative to the support size (style.font_size). The authored headline scale
# applies only without frame dimensions; otherwise the headline is fitted.
HEADLINE_SCALE = 3.4
SUPPORT_SCALE = 1.
# The headline row spans this share of the frame width (portrait; landscape,
# where it sits beside the speaker) unless its height would pass the cap.
HEADLINE_WIDTH_PORTRAIT = .85
HEADLINE_WIDTH_LANDSCAPE = .50
HEADLINE_MAX_HEIGHT = .18
# Rounding headroom inside the platform-safe canvas, so a full-width headline
# is not shrunk a whole fit step for a pixel.
HEADLINE_CANVAS_SHARE = .98
# A two-word headline keeps its companion only while it stays this many times
# the support size; otherwise the companion returns to support.
MIN_HEADLINE_RATIO = 2.
# Every headline stays at least this many times its support size (Rahul
# 2026-11-29: a headline must always read bigger than the words around it,
# and highlights must not be dropped to get there). When the fitted headline
# falls short, that block's support shrinks to restore the ratio, down to
# MIN_SUPPORT_SHARE of its size; only below that does the block show support
# only. A full-width portrait headline of six letters reaches about 1.4x the
# 7.75% support, so a higher ratio would shrink most portrait support.
MIN_HEADLINE_SUPPORT_RATIO = 1.3
MIN_SUPPORT_SHARE = .75
# Breathing room between the headline row and the support beneath it.
HEADLINE_GAP_EM = .3
# A companion joins the headline only while both stay short enough to be huge.
MAX_HEADLINE_CHARS = 14
# Headline sizes tried, largest first, before the whole block shrinks.
HEADLINE_FIT_STEPS = (1., .85, .72, .6, .5)
# Filler joins a neighbour only across a short pause and while the merged
# block (and so its support) stays short.
FILLER_MERGE_GAP_SECONDS = .6
MAX_MERGED_BLOCK_WORDS = 4
# Headline budget: at most one block in this many, and this far apart in time.
HEADLINE_BLOCK_INTERVAL = 3
HEADLINE_MIN_GAP_SECONDS = 2.


# Lexically weak but still meaningful words ("ANYONE", "EVERYTHING", "NEW"):
# headline-eligible only when a block has no stronger content word. Every
# other stopword (articles, pronouns, auxiliaries, prepositions, fillers) never is.
WEAK_HEADLINE_WORDS = frozenset({
    "anyone", "anything", "everyone", "everything", "nothing", "someone", "something",
    "somebody", "everywhere", "nowhere", "people", "person", "thing", "things", "stuff",
    "time", "day", "way", "side", "part", "lot", "all", "one", "two", "first", "new", "old",
    "more", "most", "good", "bad", "big", "little", "small", "never", "always", "today",
    "tomorrow", "tonight", "yesterday", "later", "soon", "else",
})


def _headline_tier(text):
    """2 for a content word, 1 for a weak headline word, 0 for a function word.

    Brands and product codes ("LG", "386H") are content words.
    """
    token = clean_token(text)
    if token in WEAK_HEADLINE_WORDS:
        return 1
    brand = token.isalnum() and len(token) >= 2 and keeps_proper_case(text, sentence_start=True)
    return 2 if token not in STOPWORDS and ((len(token) >= 3 and token.isalpha()) or token.isdigit()
                                            or brand) else 0


def _support_lowercase(plans):
    """Per block, which support words take lower case (proper nouns keep theirs)."""
    words = [w for plan in plans for w in plan.caption.words]
    starts = iter(sentence_start_flags([w.text for w in words]))
    return [tuple(not keeps_proper_case(w.text, next(starts)) for w in plan.caption.words) for plan in plans]


def _content_word(text):
    return _headline_tier(text) == 2


def _word_key(word):
    return (word.text, word.start, word.end)


def word_stress_scores(plans, word_prominence):
    """Measured prominence per word, keyed by the word (blocks may split later)."""
    return {_word_key(w): item.score for plan, row in zip(plans, word_prominence or ())
            for w, item in zip(plan.caption.words, row)}


def headline_key(plan, word_stress=None):
    """The headline's lead word, or None for a block of function words only.

    The sealed stress winner leads when it is a content word; otherwise the
    block's strongest content word (measured prominence, then length) does,
    and a weak headline word only when there is no content word.
    """
    words = plan.caption.words
    key = plan.dynamic_hero_index if plan.primary_span else None
    if key is not None and 0 <= key < len(words) and _content_word(words[key].text):
        return key
    eligible = [k for k, w in enumerate(words) if _headline_tier(w.text)]
    scores = word_stress or {}
    return max(eligible, key=lambda k: (_headline_tier(words[k].text), scores.get(_word_key(words[k]), 0.),
                                        len(clean_token(words[k].text)), k), default=None)


def headline_indices(plan, word_stress=None):
    """The headline's lead word plus at most one adjacent eligible word, in order.

    A weak headline word joins only a content word ("FIRST GIRLFRIEND").
    """
    words = plan.caption.words
    key = headline_key(plan, word_stress)
    if key is None:
        return ()
    for neighbour in (key - 1, key + 1):
        if (0 <= neighbour < len(words)
                and _headline_tier(words[neighbour].text) + _headline_tier(words[key].text) >= 3
                and len(clean_token(words[key].text)) + len(clean_token(words[neighbour].text))
                <= MAX_HEADLINE_CHARS):
            return tuple(sorted((key, neighbour)))
    return (key,)


def _headline_flashes(plans, i, word_stress=None):
    """Whether block ``i`` would show a headline word too briefly to read.

    A word appears at its own spoken onset and leaves when the next block
    starts, so a headline that ends its block can flash by. The limit is the one
    punch landings already keep.
    """
    words = plans[i].caption.words
    leaves = plans[i + 1].caption.start if i + 1 < len(plans) else words[-1].end + .6
    latest = max(headline_indices(plans[i], word_stress))
    return leaves - words[latest].start < PUNCH_MIN_DISPLAY_SECONDS


def select_headline_blocks(plans, word_stress=None, heroes=()):
    """Blocks that carry a headline: about one in ``HEADLINE_BLOCK_INTERVAL``.

    A candidate's headline is a content word with stress evidence: the block
    holds a phrase stress winner, or its headline word was measured (a spoken
    phrase has one winner but often spans several blocks), and every headline
    word stays on screen long enough to read (``_headline_flashes``). Redline heroes rank
    first, then phrase winners, then the headline's measured stress, then its
    length; each pick keeps ``HEADLINE_BLOCK_INTERVAL`` blocks and
    ``HEADLINE_MIN_GAP_SECONDS`` from every other.
    """
    scores = word_stress or {}

    def rank(i):
        plan = plans[i]
        word = plan.caption.words[headline_key(plan, word_stress)]
        return (i in heroes, bool(plan.primary_span), scores.get(_word_key(word), 0.),
                len(clean_token(word.text)), -i)

    candidates = [i for i, plan in enumerate(plans)
                  if (key := headline_key(plan, word_stress)) is not None
                  and _content_word(plan.caption.words[key].text)
                  and not _headline_flashes(plans, i, word_stress)
                  and (plan.primary_span or _word_key(plan.caption.words[key]) in scores)]
    chosen = []
    for i in sorted(candidates, key=rank, reverse=True):
        if all(abs(i - j) >= HEADLINE_BLOCK_INTERVAL
               and abs(plans[i].caption.start - plans[j].caption.start) >= HEADLINE_MIN_GAP_SECONDS
               for j in chosen):
            chosen.append(i)
    return set(chosen)


def _join(first, second, lead_second):
    """One block of ``first`` then ``second``'s words, keeping the lead block's evidence."""
    from magic_hour_subtitles.core.models import ExpressionType
    lead, shift = (second, len(first.caption.words)) if lead_second else (first, 0)
    words = [*first.caption.words, *second.caption.words]
    moved = lambda k: None if k is None else k + shift
    return replace(lead, caption=Caption(words),
        primary_span=tuple(k + shift for k in lead.primary_span),
        dynamic_hero_index=moved(lead.dynamic_hero_index), hero_emphasis_index=moved(lead.hero_emphasis_index),
        confident_emphasis_index=moved(lead.confident_emphasis_index),
        keyword_spans=(), keyword_indices=(), semantic_font_roles=(),
        expression_types=(ExpressionType.NONE,) * len(words), hold_until=second.hold_until,
        prominence_reasons=(*lead.prominence_reasons, 'pastor:merged-filler'))


def merge_filler_blocks(plans, word_stress=None):
    """Fold blocks without any content word ("that we,") into a neighbour's support.

    The following block is preferred (filler usually leads into the next
    phrase), then the previous one; a neighbour with a headline wins over one
    without. Filler stays alone only across a long pause or when the merged
    block would grow too long. Word objects and timestamps are unchanged.
    """
    result = list(plans)
    changed = True
    while changed and len(result) > 1:
        changed = False
        for i, plan in enumerate(result):
            if headline_indices(plan, word_stress):
                continue
            options = []
            for j in (i + 1, i - 1):
                if not 0 <= j < len(result):
                    continue
                a, b = sorted((i, j))
                if (result[b].caption.start - result[a].caption.end <= FILLER_MERGE_GAP_SECONDS
                        and len(result[a].caption.words) + len(result[b].caption.words)
                        <= MAX_MERGED_BLOCK_WORDS):
                    options.append((not headline_indices(result[j], word_stress), a, b, j == b))
            if options:
                _, a, b, lead_second = min(options, key=lambda option: option[0])
                result[a:b + 1] = [_join(result[a], result[b], lead_second)]
                changed = True
                break
    return result


def _headline_only(plan):
    """The headline row alone, as its own block (for measuring)."""
    headline, row = tuple(plan.primary_span), plan.resolved_lines[0]
    return replace(plan, caption=Caption([plan.caption.words[k] for k in headline]),
        resolved_word_styles=tuple(plan.resolved_word_styles[k] for k in headline),
        resolved_lines=(replace(row, word_start=0, word_end=len(headline),
                                word_indices=tuple(range(len(headline))), gap_after_em=0.),),
        primary_span=tuple(range(len(headline))))


def fit_headline_scale(plan, video, style, layout, composition):
    """Size the headline row to its frame-width share, capped at the height share."""
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    if not plan.primary_span:
        return plan
    engine = LayoutEngine(video, style, layout, composition_policy=composition)
    share = HEADLINE_WIDTH_PORTRAIT if video.height > video.width else HEADLINE_WIDTH_LANDSCAPE
    # The platform-safe canvas bounds the share (vertical-feed action rails).
    target = min(share * video.width, HEADLINE_CANVAS_SHARE * engine.area_width)
    for _ in range(3):  # word spacing and shadow padding are not exactly linear in size
        width, height = engine.measure_dynamic_caption(_headline_only(plan))
        factor = min(target / max(1., width), HEADLINE_MAX_HEIGHT * video.height / max(1., height))
        if abs(factor - 1.) < .01:
            break
        plan = _scale_headline(plan, factor)
    return plan


def compile_stressed_headline_treatments(plans, template, *, style=None, layout=None, video_info=None,
                                         word_stress=None):
    palette = resolve_palette(template.palette_id)
    body = str(FONT_REGISTRY[template.preset.primary_font].path)
    hero = str(FONT_REGISTRY[template.preset.hero_font].path)
    plans = merge_filler_blocks(plans, word_stress)
    heroes = set(select_hero_blocks(plans, template))
    headlined = select_headline_blocks(plans, word_stress, heroes)
    measured = style is not None and layout is not None and video_info is not None
    lowercase = _support_lowercase(plans)

    def resolve(plan, headline, key, intensity, lower):
        count = len(plan.caption.words)
        roles = tuple(ResolvedWordStyle(hero, HEADLINE_SCALE, palette.accent, uppercase=True) if k in headline
                      else ResolvedWordStyle(body, SUPPORT_SCALE, palette.primary, lowercase=lower[k])
                      for k in range(count))
        support = tuple(k for k in range(count) if k not in headline)
        # Keep the two spoken runs around a removed headline distinct. Joining
        # them into one row can read as a different phrase ("you have to today").
        runs = []
        for k in support:
            if runs and k == runs[-1][-1] + 1:
                runs[-1].append(k)
            else:
                runs.append([k])
        # Rows follow spoken order: support before the headline above it,
        # support after it below, so the block reads as said.
        rows = sorted(((headline,) if headline else ()) + tuple(tuple(run) for run in runs),
                      key=lambda row: row[0])
        at = rows.index(headline) if headline else None
        lines = tuple(ResolvedCaptionLine(
            row[0], row[-1] + 1, body, hero, SUPPORT_SCALE, HEADLINE_SCALE, palette.primary, palette.accent,
            'center', word_indices=row,
            gap_after_em=HEADLINE_GAP_EM if at is not None and k + 1 < len(rows) and k in (at - 1, at) else 0.)
            for k, row in enumerate(rows))
        reason = 'pastor:' + intensity.lower()
        resolved = replace(plan, resolved_lines=lines, resolved_word_styles=roles,
            primary_span=headline, dynamic_hero_index=key, design_intensity=intensity,
            design_composition='stressed_headline' if headline else 'quiet_support',
            prominence_reasons=plan.prominence_reasons if reason in plan.prominence_reasons
            else (*plan.prominence_reasons, reason))
        return fit_headline_scale(resolved, video_info, style, layout, template.composition) if measured else resolved

    result = []
    for i, plan in enumerate(plans):
        headline = headline_indices(plan, word_stress) if i in headlined else ()
        key = headline_key(plan, word_stress) if headline else None
        intensity = ('HERO' if i in heroes else 'ACCENT') if headline else 'BASE'
        resolved = resolve(plan, headline, key, intensity, lowercase[i])
        if measured and len(headline) == 2 and _headline_ratio(resolved) < MIN_HEADLINE_RATIO:
            # A companion that keeps the headline from dominating goes back to support.
            resolved = resolve(plan, (key,), key, intensity, lowercase[i])
        if measured:
            fitted = fit_stressed_headline_block(resolved, video_info, style, layout, template.composition)
            if headline and not _keeps_hierarchy(fitted):
                fitted = _restore_hierarchy(fitted, video_info, style, layout, template.composition)
            if headline and not _keeps_hierarchy(fitted):
                # Support would have to shrink too far: this block shows support only.
                plain = resolve(plan, (), None, 'BASE', lowercase[i])
                fitted = fit_stressed_headline_block(replace(plain, prominence_reasons=(
                    *plain.prominence_reasons, 'pastor:headline-demoted:hierarchy')),
                    video_info, style, layout, template.composition)
            resolved = fitted
        result.append(resolved)
    return result


def _keeps_hierarchy(plan):
    """Support at least ``MIN_SUPPORT_SHARE`` and every headline word ``MIN_HEADLINE_SUPPORT_RATIO`` times it."""
    head = set(plan.primary_span)
    support = [w.scale for k, w in enumerate(plan.resolved_word_styles) if k not in head]
    big = [w.scale for k, w in enumerate(plan.resolved_word_styles) if k in head]
    if not support:
        return True  # a headline alone has nothing to stand above
    largest = max(support)
    return (all(s >= SUPPORT_SCALE * MIN_SUPPORT_SHARE * .999 for s in support)
            and all(b >= MIN_HEADLINE_SUPPORT_RATIO * .999 * largest for b in big))


def _restore_hierarchy(plan, video, style, layout, composition):
    """``plan`` with only its support shrunk until the headline is the minimum ratio of it."""
    from magic_hour_subtitles._4_layout.resolved_caption_fit import fit_resolved_caption
    head = set(plan.primary_span)
    support = max((w.scale for k, w in enumerate(plan.resolved_word_styles) if k not in head), default=0.)
    big = min((w.scale for k, w in enumerate(plan.resolved_word_styles) if k in head), default=0.)
    if not support or not big:
        return plan
    target = min(support, big / MIN_HEADLINE_SUPPORT_RATIO)
    factor = target / support
    shrunk = replace(plan,
        resolved_word_styles=tuple(w if k in head else replace(w, scale=w.scale * factor)
                                   for k, w in enumerate(plan.resolved_word_styles)),
        resolved_lines=tuple(replace(line, primary_scale=line.primary_scale * factor)
                             for line in plan.resolved_lines),
        prominence_reasons=(*plan.prominence_reasons, f'pastor:support-shrunk-for-headline:{target:.2f}'))
    return fit_resolved_caption(shrunk, video, style, layout, composition)


def _headline_ratio(plan):
    head = set(plan.primary_span)
    return min((w.scale for k, w in enumerate(plan.resolved_word_styles) if k in head), default=0.) / SUPPORT_SCALE


def _scale_headline(plan, factor):
    """The same block with only its headline words' authored size reduced."""
    headline = set(plan.primary_span)
    return replace(plan,
        resolved_word_styles=tuple(replace(w, scale=w.scale * factor) if k in headline else w
                                   for k, w in enumerate(plan.resolved_word_styles)),
        resolved_lines=tuple(replace(line, keyword_scale=line.keyword_scale * factor)
                             for line in plan.resolved_lines))


def _wrap_support(plan, video, style, layout, composition, max_width):
    """Split a too-wide support row into balanced rows (spoken order kept).

    The fewest rows that fit win, up to the template's row limit, so support
    keeps its size instead of the block shrinking; the narrowest split is
    kept when none fits.
    """
    from itertools import combinations
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    engine = LayoutEngine(video, style, layout, composition_policy=composition)
    area = min(engine.area_width, max_width) if max_width is not None else engine.area_width
    head = tuple(plan.primary_span)
    rows_ = [k for k, line in enumerate(plan.resolved_lines) if line.indices != head]
    if not rows_:
        return plan
    at = max(rows_, key=lambda k: len(plan.resolved_lines[k].indices))
    support = plan.resolved_lines[at]
    words = support.indices
    spare = layout.max_lines - len(plan.resolved_lines)
    if engine.measure_dynamic_caption(plan)[0] <= area or len(words) < 2 or spare < 1:
        return plan

    def split(cuts):
        rows = [words[a:b] for a, b in zip((0, *cuts), (*cuts, len(words)))]
        return replace(plan, resolved_lines=(*plan.resolved_lines[:at], *(
            replace(support, word_start=row[0], word_end=row[-1] + 1, word_indices=row,
                    gap_after_em=support.gap_after_em if k == len(rows) - 1 else 0.)
            for k, row in enumerate(rows)), *plan.resolved_lines[at + 1:]))
    width = lambda candidate: engine.measure_dynamic_caption(candidate)[0]
    best = plan
    for count in range(1, min(spare, len(words) - 1) + 1):
        best = min((split(cuts) for cuts in combinations(range(1, len(words)), count)), key=width)
        if width(best) <= area:
            break
    # Only wrap when support, not the headline, is what is too wide.
    return best if width(best) < width(plan) else plan


def fit_stressed_headline_block(plan, video, style, layout, composition, max_width=None, max_height=None):
    """Wrap wide support, shrink a wide headline on its own, then fit the block.

    Support wraps into balanced rows (up to the row limit) and keeps its size
    while a smaller headline is enough; the headline never shrinks below
    ``MIN_HEADLINE_SUPPORT_RATIO`` times the support. The final step shrinks
    every role together.
    """
    from magic_hour_subtitles._4_layout.resolved_caption_fit import fit_resolved_caption
    if any(line.indices != tuple(plan.primary_span) for line in plan.resolved_lines):
        plan = _wrap_support(plan, video, style, layout, composition, max_width)
    fitted = plan
    floor = min(1., MIN_HEADLINE_SUPPORT_RATIO / _headline_ratio(plan)) if plan.primary_span else 1.
    steps = sorted({max(floor, f) for f in HEADLINE_FIT_STEPS}, reverse=True)
    for factor in (steps if plan.primary_span else (1.,)):
        fitted = fit_resolved_caption(_scale_headline(plan, factor) if factor != 1. else plan,
                                      video, style, layout, composition,
                                      max_width=max_width, max_height=max_height)
        support = [w.scale for k, w in enumerate(fitted.resolved_word_styles) if k not in plan.primary_span]
        if all(scale >= SUPPORT_SCALE * .999 for scale in support):
            return fitted
    return fitted


# Landscape face-side widths (fraction of frame width), widest first.
LANDSCAPE_FACE_SIDE_WIDTHS = (.45, .40, .34)
# Beside the face, support keeps at least this share of its authored size and
# the headline stays at least MIN_HEADLINE_SUPPORT_RATIO times the support
# (twice before revision 9; at the larger support that dropped 9 of 44
# highlights on the bladeless-turbine clip).
FACE_SIDE_MIN_SUPPORT = 1.
# Close-ups also try narrower support wrapping, without reducing support size.
CLOSE_UP_FACE_SIDE_WIDTHS = tuple(round(.28 - .01 * k, 2) for k in range(11))


def _close_up(placement):
    """The top line found no conflict-free position while a face was present."""
    return getattr(placement, 'degraded', False) and getattr(placement, 'person_present', False)


def _face_pushed(reading_line):
    """Blocks the top reading line moved (or still holds) off a face.

    Close-ups count too: the face fills the band, so the line can only offer
    a degraded spot on the face.
    """
    pushed, holding = [], False
    for placement in reading_line:
        reason = placement.change_reason or ''
        holding = (reason.startswith('face-occlusion') or _close_up(placement)
                   or (holding and reason == 'stable-offset-line'))
        pushed.append(holding)
    return pushed


def _legible(fitted, authored, min_support=FACE_SIDE_MIN_SUPPORT):
    head = set(authored.primary_span)
    support = [w.scale for k, w in enumerate(fitted.resolved_word_styles) if k not in head]
    big = [w.scale for k, w in enumerate(fitted.resolved_word_styles) if k in head]
    return (all(s >= SUPPORT_SCALE * min_support for s in support)
            and all(b >= MIN_HEADLINE_SUPPORT_RATIO * .999 * max(support, default=SUPPORT_SCALE) for b in big))


def _fit_close_up_block(plan, video, style, layout, composition, max_width, *, minimum_headline=False):
    """Fit only the headline; preserve support and the minimum hierarchy ratio.

    Return the smallest legal candidate if it cannot fit. Placement must reject
    it or demote its headline, never silently shrink the support to make it fit.
    """
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    engine = LayoutEngine(video, style, layout, composition_policy=composition)
    head = set(plan.primary_span)
    support = max((w.scale for k, w in enumerate(plan.resolved_word_styles) if k not in head),
                  default=SUPPORT_SCALE)
    minimum = min(1., MIN_HEADLINE_SUPPORT_RATIO * support / _headline_ratio(plan)) if head else 1.
    factors = sorted({max(minimum, f) for f in HEADLINE_FIT_STEPS}, reverse=True) if head else (1.,)
    if minimum_headline:
        factors = (minimum,)
    for factor in factors:
        candidate = _scale_headline(plan, factor)
        if any(line.indices != tuple(candidate.primary_span) for line in candidate.resolved_lines):
            candidate = _wrap_support(candidate, video, style, layout, composition, max_width)
        if engine.measure_dynamic_caption(candidate)[0] <= max_width:
            return candidate
    return candidate


# Share of a tight face box (forehead to chin, no safety margin) a reading
# line may cover before the shot moves off it. A chest-level headline grazing
# the chin measures up to ~6%; text across a mouth or face measures 12%+.
MAX_FACE_CROSSING = .10


def _crosses_face(placement_plan, analyses, video):
    """Whether the block's rectangle covers a confident face's own box."""
    p = placement_plan.placement
    start, end = placement_plan.display_start, placement_plan.display_end
    for frame in analyses:
        if not start <= frame.timestamp <= end:
            continue
        for face in frame.face_directions:
            if face.confidence < .7:
                continue
            x0, y0, x1, y1 = (face.box[0] * video.width, face.box[1] * video.height,
                              face.box[2] * video.width, face.box[3] * video.height)
            area = max(1., (x1 - x0) * (y1 - y0))
            overlap = (max(0., min(x1, p.x + p.width) - max(x0, p.x))
                       * max(0., min(y1, p.y + p.height) - max(y0, p.y)))
            if overlap / area > MAX_FACE_CROSSING:
                return True
    return False


def _support_only(plan, template, *, band=False):
    """Spend this block's headline slot without reallocating it to a neighbour."""
    body = str(FONT_REGISTRY[template.preset.primary_font].path)
    color = resolve_palette(template.palette_id).primary
    count = len(plan.caption.words)
    mode = 'close-up-band' if band else 'face-side'
    return replace(plan, primary_span=(), dynamic_hero_index=None, design_intensity='BASE',
        design_composition='quiet_support',
        # A demoted headline word takes the support case rule (block-initial
        # means sentence-initial here); support words keep their sealed case.
        resolved_word_styles=tuple(ResolvedWordStyle(body, SUPPORT_SCALE, color, lowercase=(
            not keeps_proper_case(word.text, k == 0) if style.uppercase else style.lowercase))
            for k, (word, style) in enumerate(zip(plan.caption.words, plan.resolved_word_styles))),
        resolved_lines=(ResolvedCaptionLine(0, count, body, body, SUPPORT_SCALE, SUPPORT_SCALE,
                                            color, color, 'center', word_indices=tuple(range(count))),),
        prominence_reasons=(*plan.prominence_reasons, f'pastor:{mode}:headline-demoted'))


# A second face counts only when a similar one is also found this close in
# time: the detector can take a raised hand for a face in a single frame.
SECOND_FACE_REPEAT_SECONDS = 1.
SECOND_FACE_SAME_CENTRE = .08  # of the frame, per axis
SECOND_FACE_SAME_SIZE = 1.6    # height ratio


def _without_flicker_faces(analyses):
    """``analyses`` without extra faces that no nearby frame of the shot repeats.

    The largest confident face of a frame always stays, and so does any other
    face seen again within ``SECOND_FACE_REPEAT_SECONDS`` in the same shot, so
    a real second person is kept.
    """
    frames = sorted(analyses, key=lambda f: f.timestamp)
    shots, shot = [], 0
    for frame in frames:
        shot += bool(frame.scene_cut)
        shots.append(shot)

    def confident(frame):
        return [d for d in frame.face_directions if d.confidence >= .7]

    def same(a, b):
        tall, short = sorted((a.box[3] - a.box[1], b.box[3] - b.box[1]), reverse=True)
        return (tall <= SECOND_FACE_SAME_SIZE * max(short, 1e-6)
                and all(abs(a.box[k] + a.box[k + 2] - b.box[k] - b.box[k + 2]) / 2 <= SECOND_FACE_SAME_CENTRE
                        for k in (0, 1)))

    result = []
    for n, frame in enumerate(frames):
        faces = confident(frame)
        if len(faces) < 2:
            result.append(frame)
            continue
        main = max(faces, key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]))
        nearby = [d for m, other in enumerate(frames) if m != n and shots[m] == shots[n]
                  and abs(other.timestamp - frame.timestamp) <= SECOND_FACE_REPEAT_SECONDS
                  for d in confident(other)]
        kept = tuple(d for d in frame.face_directions
                     if d.confidence < .7 or d is main or any(same(d, other) for other in nearby))
        result.append(frame if len(kept) == len(frame.face_directions)
                      else replace(frame, face_directions=kept))
    return result


def plan_stressed_headline_face_side(plans, template, *, style, layout, video_info, analyses,
                                     occupancy_track, safe_area, reading_line, measure):
    """Landscape: beside the speaker when a face blocks the top reading line.

    Only shot epochs whose top-line blocks were pushed off a face move. The
    shared fixed-composition planner (shot epochs, facing side else opposite
    side, face clearance, occupancy exclusions, motion reservation) places the
    epoch when every block in it, refitted to one width, fits beside the single
    confident face and stays legible. Close-up epochs then try narrower widths
    with support unchanged and the headline at least the minimum ratio of it. An unfit
    headline then becomes support, without reallocating its budget. Otherwise
    the epoch keeps the reading line (``reading_line``, index-aligned).
    """
    from ..motion.keyframe_motion import motion_extent, resolve_motion_preset
    from ..placement.placement import PlacementPlanner
    from ..placement.placement import face_side_epochs, single_confident_face
    analyses = _without_flicker_faces(analyses)
    pushed = _face_pushed(reading_line)
    close_up = [_close_up(p) for p in reading_line]
    extent = motion_extent(resolve_motion_preset(template.keyframe_motion))
    # Headline motion is in em of the headline itself.
    em_px = style.font_size * max((w.scale for p in plans for w in p.resolved_word_styles),
                                  default=HEADLINE_SCALE)

    def motion_padding(width, height):
        return extent.padding(width, height, em_px)

    out_plans, out_placements = list(plans), list(reading_line)
    reasons = ['pastor:reading-line'] * len(plans)
    decided = set()
    from magic_hour_subtitles._4_layout.resolved_caption_fit import minimum_readable_font_size
    floor = max(minimum_readable_font_size(video_info), round(video_info.height * .065))
    # A block whose frames hold two faces (typically one spanning a cut into a
    # wide shot) keeps the reading line on its own instead of holding its
    # whole epoch off the speaker's side.
    probe = PlacementPlanner(video_info, layout, production=True, occupancy_track=occupancy_track,
                             face_side_only=True, safe_area=safe_area, motion_padding=motion_padding)
    ambiguous = {i for indices, contexts in probe.fixed_face_side_epochs(plans, analyses)
                 for i, c in zip(indices, contexts) if c['speaker_ambiguous']}
    kept = [i for i in range(len(plans)) if i not in ambiguous]
    for i in ambiguous:
        reasons[i] = 'pastor:reading-line:ambiguous-speaker'
    # Beside the face first at every width; then, for close-ups still on the
    # face, the planner's verified lower band (clear of faces and source text).
    widths = (*LANDSCAPE_FACE_SIDE_WIDTHS, *CLOSE_UP_FACE_SIDE_WIDTHS)
    # Width fitting first preserves the largest headline. A minimum-headline
    # pass also addresses height-only failures before any slot is demoted.
    passes = [(ratio, False, minimum, demote) for minimum, demote in
              ((False, False), (True, False), (True, True)) for ratio in widths]
    passes += [(ratio, True, True, demote) for demote in (False, True) for ratio in widths]
    epochs = probe.fixed_face_side_epochs([plans[i] for i in kept], analyses)
    for ratio, band, minimum, demote in passes:
        narrow = ratio in CLOSE_UP_FACE_SIDE_WIDTHS
        if (narrow or band) and not any(close_up[i] and i not in decided for i in kept):
            continue
        # Close-up passes refit only blocks of still-undecided epochs.
        fitted = [_fit_close_up_block(p, video_info, style, layout, template.composition,
                                      max_width=round(video_info.width * ratio), minimum_headline=minimum)
                  if i not in decided else p for i, p in enumerate(plans)]
        if demote:
            # A headline must fit every context in its epoch, just as the shared
            # maximum rectangle must. Drop only blocking headlines, after all
            # headline-only width attempts have failed; never rerun selection.
            for indices, contexts in epochs:
                for k in indices:
                    i = kept[k]
                    if i in decided or not fitted[i].primary_span:
                        continue
                    size = measure(fitted[i])
                    # The lower band is a different pocket: failure beside
                    # the face says nothing about whether a headline fits here.
                    fits = (probe.fixed_face_side_fallback(contexts, size)[1] if band else
                            any(probe.fixed_face_side_fits(contexts, size, side)
                                for side in ('facing', 'opposite')))
                    if not _legible(fitted[i], fitted[i]) or not fits:
                        fitted[i] = _fit_close_up_block(_support_only(plans[i], template, band=band), video_info,
                            style, layout, template.composition, max_width=round(video_info.width * ratio))
        planner = PlacementPlanner(video_info, layout, production=True, occupancy_track=occupancy_track,
                                   face_side_only=True, safe_area=safe_area, motion_padding=motion_padding)
        subset = [fitted[i] for i in kept]
        placed = planner.plan_fixed_face_side(subset, analyses, [measure(p) for p in subset])
        face = list(reading_line)
        for k, i in enumerate(kept):
            face[i] = placed[k]
        for group in ([kept[k] for k in g] for g in face_side_epochs(placed)):
            if decided & set(group):
                continue
            if not any(pushed[i] for i in group):
                decided |= set(group)  # the top line is clear of faces here
                continue
            if (narrow or band) and not any(close_up[i] for i in group):
                continue
            if band:
                # Verified lower band: every block clear, same size limits.
                if all(not face[i].placement.name.startswith('FACE_') and not face[i].degraded
                       for i in group) and all(
                        _legible(fitted[i], fitted[i]) and all(
                            round(style.font_size * w.scale) >= floor for w in fitted[i].resolved_word_styles)
                        for i in group):
                    for i in group:
                        out_plans[i], out_placements[i] = fitted[i], face[i]
                        reasons[i] = f'pastor:close-up-band:width={ratio:g}'
                    decided |= set(group)
                continue
            why = next((('no-reliable-face' if not face[i].person_present else
                         'does-not-fit-beside-face' if not face[i].placement.name.startswith('FACE_') else
                         'degraded' if face[i].degraded else 'multiple-faces')
                        for i in group if not (face[i].placement.name.startswith('FACE_') and not face[i].degraded
                        and single_confident_face(analyses, face[i].display_start, face[i].display_end))), None)
            if why is None and not all(_legible(fitted[i], fitted[i]) for i in group):
                why = 'support-too-small'
            if why is None and any(round(style.font_size * w.scale) < floor
                                   for i in group for w in fitted[i].resolved_word_styles):
                why = 'font-below-readable-floor'
            if why is not None:
                for i in group:
                    reasons[i] = f'pastor:reading-line:{why}'
                continue
            for i in group:
                out_plans[i], out_placements[i] = fitted[i], face[i]
                reasons[i] = f'pastor:face-side:width={ratio:g}'
            decided |= set(group)
    # A shot that cannot sit beside the face as one composition must not fall
    # back to a reading line across it. First, every block keeps its headline:
    # tall headline blocks usually fit beside the face even when wide support
    # lines do not, so each block takes the planner's own verified position
    # (beside the face, else its lower-center line). Only when some block has
    # no verified position does the whole shot take one lower-center band,
    # making room as close-ups do. Blocks hang from the band's top edge.
    from magic_hour_subtitles.core.models import Placement
    for indices, contexts in epochs:
        group = [kept[k] for k in indices]
        if decided & set(group) or not any(_crosses_face(reading_line[i], analyses, video_info) for i in group):
            # Text that only touches a face's safety margin (a chest-level line
            # below the chin) keeps its reading line and headlines.
            continue
        planner = PlacementPlanner(video_info, layout, production=True, occupancy_track=occupancy_track,
                                   face_side_only=True, safe_area=safe_area, motion_padding=motion_padding)
        placed_mix = False
        for ratio in widths:
            side_fit = {i: _fit_close_up_block(plans[i], video_info, style, layout, template.composition,
                                               max_width=round(video_info.width * ratio))
                        for i in group}
            if not all(_legible(side_fit[i], side_fit[i]) and all(
                    round(style.font_size * w.scale) >= floor for w in side_fit[i].resolved_word_styles)
                       for i in group):
                continue
            mixed = planner.plan_fixed_face_side([side_fit[i] for i in group], analyses,
                                                 [measure(side_fit[i]) for i in group])
            if all(not p.degraded and (p.placement.name.startswith('FACE_') or p.placement.name == 'bottom-center')
                   for p in mixed):
                for i, p in zip(group, mixed):
                    out_plans[i], out_placements[i] = side_fit[i], p
                    reasons[i] = f'pastor:shot-face-side-or-band:width={ratio:g}'
                placed_mix = True
                break
        if placed_mix:
            decided |= set(group)
            continue
        # Make room as close-ups do: headlines at their minimum ratio, then the
        # tallest headlines become support one by one. Support never shrinks.
        candidates = {i: plans[i] for i in group}
        minimal = {i: _fit_close_up_block(plans[i], video_info, style, layout, template.composition,
                                          max_width=video_info.width, minimum_headline=True)
                   for i in group}
        attempts = [dict(candidates), dict(minimal)]
        demoted = dict(minimal)
        for i in sorted((i for i in group if plans[i].primary_span), key=lambda i: -measure(minimal[i])[1]):
            demoted = {**demoted, i: _support_only(plans[i], template, band=True)}
            attempts.append(demoted)
        def place_shot(attempt):
            """Verified lower-center placements for the whole shot, or None."""
            sizes = [measure(attempt[i]) for i in group]
            maximum = (max(w for w, _ in sizes), max(h for _, h in sizes))
            band, verified, _note = probe.fixed_face_side_fallback(contexts, maximum)
            if band is None:
                return None
            if verified:
                return [Placement('bottom-center', round(band.x + (maximum[0] - width) / 2), band.y,
                                  width, height, 'center') for width, height in sizes]
            # Source text in part of the shot: blocks share one lower line
            # wherever they can and step only where it blocks them.
            runs = probe.fixed_face_side_runs(contexts, sizes, band.y + maximum[1] / 2)
            return [p for p, _ok, _n in runs] if all(ok for _p, ok, _n in runs) else None

        def place_alone(i, candidate):
            """``candidate`` for block ``i`` judged on its own: (plan, placement, width) or None."""
            for ratio in widths:
                alone = _fit_close_up_block(candidate, video_info, style, layout, template.composition,
                                            max_width=round(video_info.width * ratio))
                if not _legible(alone, alone) or any(round(style.font_size * w.scale) < floor
                                                     for w in alone.resolved_word_styles):
                    continue
                single = planner.plan_fixed_face_side([alone], analyses, [measure(alone)])[0]
                if not single.degraded and (single.placement.name.startswith('FACE_')
                                            or single.placement.name == 'bottom-center'):
                    return alone, single, ratio
            return None

        placements = None
        for attempt in attempts:
            placements = place_shot(attempt)
            if placements is not None:
                break
        if placements is None:
            # No band serves the whole shot. A block whose own line crosses a
            # face still takes a verified spot alone, giving up its headline
            # only when it needs to; the others keep their reading line.
            for i in group:
                if not _crosses_face(reading_line[i], analyses, video_info):
                    continue
                found = place_alone(i, plans[i])
                if found is None and plans[i].primary_span:
                    found = place_alone(i, _support_only(plans[i], template, band=True))
                if found is not None:
                    out_plans[i], out_placements[i] = found[0], found[1]
                    reasons[i] = f'pastor:block-face-clear:width={found[2]:g}'
                    decided.add(i)
            continue
        # Give back any headline the shot still has room for, shortest first.
        for i in sorted((i for i in group if attempt[i] is not minimal[i] and plans[i].primary_span),
                        key=lambda i: measure(minimal[i])[1]):
            restored = place_shot({**attempt, i: minimal[i]})
            if restored is not None:
                attempt, placements = {**attempt, i: minimal[i]}, restored
        for i, p in zip(group, placements):
            out_plans[i], reasons[i] = attempt[i], 'pastor:shot-safe-band'
            out_placements[i] = replace(reading_line[i], placement=p, persistent_anchor=p.name,
                                        degraded=False, fallback_reason='shot-safe-band',
                                        change_reason=reading_line[i].change_reason)
        # A headline the shared band had no room for may still fit on its own
        # (its words may come after transient source text has gone): judged
        # alone, beside the face or on its own verified lower line, it keeps
        # its yellow word.
        for i in group:
            if not plans[i].primary_span or out_plans[i].primary_span:
                continue
            if not _crosses_face(reading_line[i], analyses, video_info):
                # Its own reading-line spot never crossed a face: keep it there.
                out_plans[i], out_placements[i] = plans[i], reading_line[i]
                reasons[i] = 'pastor:headline-restored:reading-line'
                continue
            found = place_alone(i, plans[i])
            if found is not None:
                out_plans[i], out_placements[i] = found[0], found[1]
                reasons[i] = f'pastor:headline-restored:width={found[2]:g}'
        decided |= set(group)
    for i, reason in enumerate(reasons):
        out_plans[i] = replace(out_plans[i], prominence_reasons=(*out_plans[i].prominence_reasons, reason))
        out_placements[i] = replace(out_placements[i], caption_plan=out_plans[i])
    return out_plans, out_placements
