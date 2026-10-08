"""Bounded manual Redline grammar; no genre, inference or pixel geometry."""
from dataclasses import replace
from math import floor
import re
from src.core.models import ResolvedCaptionLine, ResolvedWordStyle
from src.core.caption_rows import group_caption_rows
from ..typography.typography import FONT_REGISTRY
from ..palette.palette_registry import resolve_palette
from ..semantics.phrase_prominence import (clean_token, STOPWORDS, CONTRAST_CUES,
    is_numeric_token, generate_phrase_candidates)
from ..semantics.semantic_rules import EMPHASIS_WORDS, TONE_ALIASES


# High phrase scores can come from surrounding context. Generic narration
# should not consume the rarer hero tier solely because it is a long word.
HERO_CONTEXT_ONLY = frozenset({'represents', 'represent', 'becoming', 'becomes',
                               'specific', 'realized', 'keep', 'keeps',
                               'kept', 'happen', 'happens', 'happened', 'utilize', 'utilizes',
                               'utilized', 'utilizing'})
GENERIC_LABELS = frozenset({'brand', 'laptop', 'listen', 'feeling'})
# Words a human caption editor reliably highlights: stakes, outcomes, extremes
# and life themes. They make a focus eligible for the strong red accent; they do
# not move focus inside a phrase (end focus and acoustic stress still decide).
REDLINE_POWER_WORDS = frozenset({
    'win', 'wins', 'won', 'winning', 'lose', 'lost', 'losing', 'fail', 'failed', 'failure',
    'success', 'succeed', 'power', 'powerful', 'dream', 'dreams', 'fear', 'scared', 'love',
    'hate', 'never', 'always', 'everything', 'nothing', 'everyone', 'nobody', 'best', 'worst',
    'biggest', 'first', 'last', 'only', 'secret', 'truth', 'free', 'money', 'rich', 'broke',
    'life', 'death', 'die', 'dead', 'kill', 'family', 'home', 'brain', 'mind', 'heart',
    'impossible', 'incredible', 'amazing', 'insane', 'crazy', 'huge', 'massive', 'perfect',
    'change', 'changed', 'achieve', 'ambition', 'ambitious', 'discipline', 'habit', 'habits',
    'addicted', 'addiction', 'craving', 'anxiety', 'pain', 'proud', 'happy', 'sad', 'angry',
    'mistake', 'risk', 'danger', 'champion', 'legend', 'hero', 'goal', 'goals', 'focus',
})
# Score that makes a power word eligible for the strong accent (floor is 7).
REDLINE_POWER_SCORE = 9.

# Degree/determiner words and honorifics never carry the information beat,
# even when a caption block happens to end on them ("my mom was pretty",
# "at the same", "Amritha Mam").
NON_FOCUS_WORDS = frozenset({'pretty', 'very', 'really', 'quite', 'same', 'exact',
                             'mam', "ma'am", 'sir', 'mr', 'mrs', 'ms', 'anymore'})
# Measured word stress (energy/pitch/duration, confidence-weighted; 0.5 is
# neutral) may move focus off the phrase end only when it is clearly stronger.
ACOUSTIC_FOCUS_FLOOR = .60
ACOUSTIC_FOCUS_MARGIN = .08


def select_redline_focus(plan, candidates, acoustic=()):
    """Choose the word a listener hears as the information beat.

    Neutral English phrasing places nuclear stress on the last content word
    ("the power of AMBITION", "social ANXIETY"), so end focus is the default.
    Quantities and contrast/negation cues genuinely move focus and override
    it. Topic lexicons (emotional, technical, emphasis words) only make a word
    eligible; they no longer outrank end focus. Clearly stronger measured
    acoustic stress ("DOUBLE 16 inch") overrides both. The combined prominence
    score mixes semantics and phrase position, so only ``acoustic_score``
    counts as acoustic evidence.
    """
    words = plan.caption.words
    candidates = [k for k in candidates
                  if clean_token(words[k].text) not in HERO_CONTEXT_ONLY | NON_FOCUS_WORDS | GENERIC_LABELS]
    if not candidates:
        return None

    def marked(k):
        token = clean_token(words[k].text)
        return 2 if is_numeric_token(token) else 1 if token in CONTRAST_CUES else 0

    def stress(k):
        return getattr(acoustic[k], 'acoustic_score', .5) if k < len(acoustic) else .5

    focus = max(candidates, key=lambda k: (marked(k), k))
    challenger = max(candidates, key=lambda k: (stress(k), k))
    if (challenger != focus and stress(challenger) >= ACOUSTIC_FOCUS_FLOOR
            and stress(challenger) - stress(focus) >= ACOUSTIC_FOCUS_MARGIN):
        return challenger
    return focus


def repeats_accented_family(word, accented):
    """True when ``word`` shares a stem with a word that already got the accent.

    A shared prefix of at least four letters covering 80% of the shorter word
    approximates one family ("crave"/"craving", "ambition"/"ambitious") while
    keeping unrelated words apart ("computer"/"company") without a morphology model.
    """
    from os.path import commonprefix
    token = clean_token(word)
    for other in map(clean_token, accented):
        shared = len(commonprefix([token, other]))
        if shared >= 4 and shared >= .8 * min(len(token), len(other)):
            return True
    return False


# Rhythm: an accent that ends its block can land alone as a "punch" caption.
PUNCH_MIN_LEADIN_SECONDS = .40   # the lead-in must be readable before the punch
PUNCH_MIN_DISPLAY_SECONDS = .45  # the punch must not flash
PUNCH_PAUSE_SECONDS = .20        # a breath after the word marks a landing
PUNCH_STRESS = .55               # measured acoustic stress that marks a landing


def split_punch_words(plans, word_prominence=None):
    """Split "the power of | AMBITION" when the accent is spoken as a landing.

    Only blocks whose selected accent is their final word qualify, with at
    least two lead-in words, enough time for both parts, and either measured
    stress, a following pause or hero strength. Word objects and timestamps
    are unchanged; the lead-in simply hands over at the accent's onset.
    """
    from src.core.models import Caption, ExpressionType
    result = []
    for i, plan in enumerate(plans):
        words = plan.caption.words
        key = plan.primary_span[0] if plan.primary_span else None
        following = plans[i + 1].caption.start if i + 1 < len(plans) else words[-1].end + .6
        row = word_prominence[i] if word_prominence and i < len(word_prominence) else ()
        stress = getattr(row[key], "acoustic_score", .5) if key is not None and key < len(row) else .5
        landing = (stress >= PUNCH_STRESS or following - words[-1].end >= PUNCH_PAUSE_SECONDS
                   or plan.hero_score >= 15.)
        if (key is None or key != len(words) - 1 or len(words) < 3 or not landing
                or words[key].start - words[0].start < PUNCH_MIN_LEADIN_SECONDS
                or following - words[key].start < PUNCH_MIN_DISPLAY_SECONDS):
            result.append(plan)
            continue
        result.append(replace(plan, caption=Caption(list(words[:key])), primary_span=(),
            v3_hero_index=None, hero_emphasis_index=None, confident_emphasis_index=None,
            hero_score=0., expression_types=(ExpressionType.NONE,) * key,
            prominence_reasons=(*plan.prominence_reasons, "redline:punch-leadin")))
        result.append(replace(plan, caption=Caption([words[key]]), primary_span=(0,),
            v3_hero_index=0, hero_emphasis_index=0, confident_emphasis_index=0,
            expression_types=(ExpressionType.NONE,),
            prominence_reasons=(*plan.prominence_reasons, "redline:punch")))
    return result


def recover_redline_focus(plans, word_prominence=None):
    """Evaluate the complete spoken phrase before applying the video budget.

    A generic preselected span must not hide a more meaningful word elsewhere
    in the same phrase. Existing lexical/structural/acoustic evidence supplies
    eligibility; selection remains deterministic and category-independent.
    """
    from ..planning.caption_analysis import V3_HERO_REJECT
    result = []
    for i, plan in enumerate(plans):
        acoustic = word_prominence[i] if word_prominence and i < len(word_prominence) else ()
        candidates = [k for k, w in enumerate(plan.caption.words)
                      if clean_token(w.text) not in STOPWORDS | V3_HERO_REJECT | HERO_CONTEXT_ONLY
                      and clean_token(w.text) not in {"right", "clearly", "wow", "usually"}]
        focus = select_redline_focus(plan, candidates, acoustic)
        evidence = generate_phrase_candidates(plan.caption.words)
        score = max((e.base_score + (2 if len(e.span)>1 else 0)
                     for e in evidence if focus in e.span), default=0.)
        token = clean_token(plan.caption.words[focus].text) if focus is not None else ''
        if TONE_ALIASES.get(token, token) in EMPHASIS_WORDS:
            # A real stakes/claim cue outranks the length-derived score of
            # generic narration. Aliases use the shared semantic vocabulary.
            score = max(score, 8.5) + 4.
        elif token in REDLINE_POWER_WORDS:
            score = max(score, REDLINE_POWER_SCORE)
        # Score the selected meaning itself; a strong neighboring word cannot
        # lend its inherited score to a vague or unrelated focus.
        signal = acoustic[focus] if focus is not None and focus < len(acoustic) else None
        stress = getattr(signal, 'acoustic_score', .5)
        semantic = getattr(signal, 'semantic_score', 0.)
        supported = score >= 6. and semantic >= .70 and stress >= .53
        if supported:
            score = max(score, 7.)
        if token and score > 0 and stress >= ACOUSTIC_FOCUS_FLOOR:
            score += 6. * (stress - .5)
        reasons = (*plan.prominence_reasons, 'redline:measured-stress') if supported or (stress >= ACOUSTIC_FOCUS_FLOOR and score > 0) else plan.prominence_reasons
        result.append(replace(plan, primary_span=(focus,) if focus is not None else (),
                              hero_score=score if focus is not None else 0.,
                              prominence_reasons=reasons))
    return result


def compile_redline_treatments(plans, template, *, style=None, layout=None, video_info=None):
    palette = resolve_palette(template.palette_id)
    body = str(FONT_REGISTRY[template.preset.primary_font].path)
    hero = str(FONT_REGISTRY[template.preset.hero_font].path)
    eligible = sorted((i for i, p in enumerate(plans) if p.primary_span
                       and p.hero_score >= template.hero_threshold
                       and clean_token(p.caption.words[p.primary_span[0]].text) not in HERO_CONTEXT_ONLY),
                      key=lambda i: (-plans[i].hero_score, i))
    heroes = []
    for i in eligible:
        if len(heroes) >= floor(len(plans) * template.hero_fraction):
            break
        if all(abs(plans[i].caption.start-plans[j].caption.start) >= template.hero_gap_seconds
               for j in heroes):
            heroes.append(i)
    result = []
    for i, plan in enumerate(plans):
        key = plan.primary_span[0] if plan.primary_span else None
        intensity = 'HERO' if i in heroes else 'ACCENT' if key is not None else 'BASE'
        count = len(plan.caption.words)
        composition = 'inline_build'
        # Quiet beats still have authored grammar. Short responses stay compact;
        # longer thoughts build a compact two-row
        # shape. Recovery after a strong beat stays inline, avoiding constant
        # spectacle without making every ordinary phrase identical.
        recovery = bool(result and result[-1].design_intensity != 'BASE')
        quiet = count <= 3 and all(clean_token(w.text) in STOPWORDS | {'yeah', 'sure', 'probably'}
                    for w in plan.caption.words)
        if intensity == 'BASE' and not recovery and not quiet:
            if count >= 4 and clean_token(plan.caption.words[0].text) in STOPWORDS:
                composition = 'support_leadin'
            elif count >= 4:
                composition = 'asymmetric_stack'
        if intensity == 'HERO':
            composition = ('isolated_hero' if count == 1 else 'support_hero_stack'
                           if key in (0, count-1) else 'hero_sandwich')
        elif intensity == 'ACCENT' and count >= 4:
            composition = 'asymmetric_stack'
        elif intensity == 'ACCENT' and count == 3:
            composition = 'support_hero_stack'
        rows = ((tuple(range(2)), tuple(range(2, count))) if composition == 'support_leadin' else
                group_caption_rows(tuple(range(count)), (key,) if key is not None else (), composition))
        # A tokenizer can emit SELF / -WORTH. Keep that spoken compound on
        # one row without changing either canonical token or its timing.
        forbidden = _compound_breaks(plan)
        rows = [list(row) for row in rows if row]
        for r in range(1, len(rows)):
            while rows[r] and rows[r][0] in forbidden:
                rows[r-1].append(rows[r].pop(0))
        rows = tuple(tuple(row) for row in rows if row)
        # Relative roles, never raw pixel sizes. Layer 4 fits their full footprint.
        support_scale = .90 if intensity == 'HERO' else 1.
        key_scale = 2.6 if intensity == 'HERO' else 1.9
        # Red is reserved for budgeted strong beats, including rare heroes.
        # Quiet and recovery captions stay white; no source-derived recoloring.
        key_color = palette.accent
        base_face = body
        roles = tuple(ResolvedWordStyle(hero if k == key else base_face,
                      key_scale if k == key else .85 if composition == 'support_leadin' and k < 2 else support_scale,
                      key_color if k == key else palette.primary) for k in range(count))
        # Inline builds retain ordinary measured wrapping. Authored multi-row
        # treatments cover every speech word in order, including all support.
        # Every row is centered on the block's reading axis: alternating
        # left/right rows read as a zig-zag on a centered reading line.
        lines = tuple(ResolvedCaptionLine(row[0], row[-1]+1, base_face, hero,
                      (.85 if composition == 'support_leadin' and r == 0 else support_scale),
                      key_scale, palette.primary, key_color, 'center')
                      for r, row in enumerate(rows) if row) if composition != 'inline_build' or forbidden else ()
        result.append(replace(plan, resolved_lines=lines, resolved_word_styles=roles,
                              design_intensity=intensity, design_composition=composition,
                              prominence_reasons=(*plan.prominence_reasons, 'redline:'+intensity.lower())))
    if style is not None and layout is not None and video_info is not None:
        result = [_fit_redline_block(p, video_info, style, layout, template.composition)
                  for p in result]
    return result


def _compound_breaks(plan):
    return tuple(i for i, word in enumerate(plan.caption.words) if i and (
        re.match(r'^[-\u2010\u2011]\w', word.text.strip()) or
        re.search(r'\w[-\u2010\u2011]$', plan.caption.words[i-1].text.strip())))


def _fit_redline_block(plan, video, style, layout, composition, max_width=None, max_height=None):
    """Fit the full block, then recover support legibility around a fixed key.

    Role recovery remains bounded by the authored role and measured together
    with the keyword. It cannot enlarge a keyword beyond the approved canvas.
    """
    from src._4_layout.resolved_caption_fit import fit_resolved_caption
    kwargs = dict(allow_reflow=True, max_width=max_width, max_height=max_height, forbidden_breaks=_compound_breaks(plan),
                  balance_rows=True)
    fitted = fit_resolved_caption(plan, video, style, layout, composition, **kwargs)
    if not plan.primary_span or len(plan.caption.words) == 1:
        return fitted
    key = plan.primary_span[0]
    key_scale = fitted.resolved_word_styles[key].scale
    # Keep visible hierarchy while avoiding microscopic support when one long
    # display word, rather than the support row, limits the complete block.
    contrast = 2. if plan.design_intensity == 'HERO' else 1.6
    roles = tuple(w if i == key else replace(w, scale=max(w.scale, min(
        plan.resolved_word_styles[i].scale, key_scale / contrast)))
        for i, w in enumerate(fitted.resolved_word_styles))
    breaks = tuple(i for i in (key, key+1) if 0 < i < len(roles))
    if set(breaks).intersection(kwargs['forbidden_breaks']):
        return fitted
    recovered = fit_resolved_caption(replace(fitted, resolved_word_styles=roles),
        video, style, layout, composition, required_breaks=breaks, **kwargs)
    # Never trade away the keyword merely to enlarge support.
    return recovered if recovered.resolved_word_styles[key].scale >= key_scale * .99 else fitted


def gate_redline_occlusion(decisions, analyses):
    """Optional hero-only occlusion; never enable a rejected safety decision."""
    result = []
    for decision in decisions:
        plan = decision.caption_plan
        evidence = [f for f in analyses if plan.caption.start <= f.timestamp <= plan.caption.end
                    and f.person_confidence >= .8 and f.foreground_map is not None]
        allowed = plan.design_intensity == 'HERO' and len(evidence) >= 2
        result.append(replace(decision, enabled=False, reason='redline:foreground-fallback',
                              rejection_code='redline_confidence_gate')
                      if decision.enabled and not allowed else decision)
    return result


# Minimum key/support scale ratio when a block is refitted into a face-side pocket.
POCKET_KEY_DOMINANCE = 1.3


# Authored key-word sizes tried, largest first, when a block must fit a face pocket.
POCKET_KEY_STEPS = (1., .85, .72, .6, .5)


def _scale_key(plan, key, factor):
    """The same block with only its key word's authored size reduced."""
    styles = tuple(replace(w, scale=w.scale * factor) if i == key else w
                   for i, w in enumerate(plan.resolved_word_styles))
    lines = tuple(replace(line, keyword_scale=line.keyword_scale * factor)
                  if line.word_start <= key < line.word_end else line for line in plan.resolved_lines)
    return replace(plan, resolved_word_styles=styles, resolved_lines=lines)


def fit_redline_subject_pockets(plans, planner, analyses, video, style, layout, composition):
    """Fit the facing pocket, or one shot-stable lower-center band.

    Font roles retain at least 55% of their authored scale and a 24px floor.
    The planner owns faces, shot stability, occupancy and platform geometry.
    """
    contexts = planner.face_side_contexts(plans, analyses)
    result = []
    fallback_epochs = set()
    degraded_epochs = {}
    for plan, context in zip(plans, contexts):
        def fit(width, height):
            if width <= 0 or height <= 0:
                return None
            key = plan.primary_span[0] if plan.primary_span else None
            # A large red key word is usually what overflows a face pocket, so
            # it is reduced on its own first; support keeps its authored size.
            for factor in (POCKET_KEY_STEPS if key is not None and len(plan.caption.words) > 1 else (1.,)):
                source = plan if factor == 1. else _scale_key(plan, key, factor)
                fitted = _fit_redline_block(source, video, style, layout, composition,
                                            max_width=width, max_height=height)
                scales = fitted.resolved_word_styles
                # Support keeps 55% of its authored size; the key word must stay
                # clearly dominant over its support; everything stays >= 24px.
                ratio = min((a.scale/b.scale for i,(a,b) in enumerate(zip(scales, plan.resolved_word_styles))
                             if i != key), default=1.)
                dominant = key is None or len(scales) == 1 or scales[key].scale >= POCKET_KEY_DOMINANCE * max(
                    w.scale for i, w in enumerate(scales) if i != key)
                readable = all(style.font_size*w.scale >= 24 for w in scales)
                if ratio >= .55 and dominant and readable:
                    return fitted
            return None
        # Every caption tries the speaker's side; one oversized block no
        # longer sends the rest of the shot to the lower fallback.
        fitted = fit(context['width'], context['height']) if context['side'] else None
        side_rejection = ('no-confident-face' if not context['side'] else
                          'pocket-too-small' if fitted is None else None)
        if fitted is not None:
            from src._4_layout.layout import LayoutEngine
            engine = LayoutEngine(video, style, layout, composition_policy=composition)
            if planner.face_side_candidate(context, engine.measure_dynamic_caption(fitted)) is None:
                side_rejection = getattr(planner, 'face_side_rejection', None) or 'rejected'
                fitted = None
        if fitted is None:
            plan = replace(plan, prominence_reasons=(*plan.prominence_reasons, 'redline:side-rejected:'+side_rejection))
            fallback_epochs.add(context['epoch'])
            band = context['fallback_band']
            if band is None or context['epoch'] in degraded_epochs:
                band = context['emergency_band']
                degraded_epochs.setdefault(context['epoch'], 'no-face-text-safe-lower-center-band')
            fitted = fit(context['safe_right']-context['safe_left'], band[1]-band[0])
            if fitted is None:
                band = context['emergency_band']
                degraded_epochs[context['epoch']] = 'readable-scale-unavailable-in-safe-band'
                fitted = fit(context['safe_right']-context['safe_left'],band[1]-band[0])
                if fitted is None:
                    # Export the bounded lower-center fit and expose the
                    # authored-scale/readability conflict in the sealed plan.
                    fitted = _fit_redline_block(plan,video,style,layout,composition,
                        max_width=context['safe_right']-context['safe_left'],max_height=band[1]-band[0])
            fitted = replace(fitted, prominence_reasons=(*fitted.prominence_reasons, 'redline:lower-center-fit'))
            if context['epoch'] in degraded_epochs:
                fitted = replace(fitted,prominence_reasons=(*fitted.prominence_reasons,
                    'redline:degraded:'+degraded_epochs[context['epoch']]))
        result.append(fitted)
    return result
