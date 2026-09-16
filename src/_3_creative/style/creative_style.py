"""Small evaluation-only style vocabulary and deterministic composer."""
from dataclasses import dataclass, replace

from .caption_style_presets import apply_caption_style_preset
from ..._4_layout.caption_composition import CaptionCompositionPolicy, CaptionComposition
from ..semantics.creative_intent import CreativeCaptionIntent, CreativeIntentMode as Mode, VisualIntensity


# Presets own concrete bundled fonts, weights, tracking and optical sizing.
TYPOGRAPHY = {
    'CLEAN': 'educational-focus', 'EDITORIAL': 'clean-editorial',
    'TECH': 'tech-premium', 'BOLD_SOCIAL': 'social-punch',
    'CINEMATIC': 'cinematic-minimal', 'IMPACT': 'sports-hype',
}
# Entrance scale, vertical movement, hero reveal scale, phrase settling.
ANIMATIONS = {
    'SOFT_FADE': (1.0, 0.0, 1.0, False),
    'FADE_UP': (1.0, .02, 1.0, False),
    'GENTLE_SCALE': (.96, 0.0, .96, False),
    'SNAP_IN': (1.0, 0.0, 1.0, False),
    'IMPACT_POP': (.90, .015, .82, False),
    'PHRASE_LAND': (.98, 0.0, .95, True),
}
# Entrance and word durations. SNAP_IN has no interpolated reveal.
SPEEDS = {'SOFT': (300, 180), 'NORMAL': (200, 130),
          'FAST': (120, 80), 'IMPACT': (100, 65)}
OPENINGS = {'CLEAN': (1.0, 0.0), 'SOFT': (.99, .005),
            'FAST': (.96, .01), 'IMPACT': (.90, .02)}
PALETTES = {
    'WARM_WHITE': ('#FFF8EE', '#FFF8EE'),
    'EDITORIAL_CREAM': ('#FFF8EE', '#F7E7CE'),
    'TECH_CYAN': ('#F5FAFF', '#DDF7FF'),
    'MOTIVATION_GOLD': ('#FFF8EE', '#FFE082'),
    'IMPACT_RED': ('#FFF8EE', '#FF6B4A'),
    'SOCIAL_MAGENTA': ('#FFF8EE', '#FF9FD5'),
}
# Existing renderer uses white glow; palette accents color text, not glow.
GLOWS = {'NONE': (0, 0, .04), 'SOFT': (25, 45, .055),
         'DIFFUSE': (35, 65, .08), 'IMPACT': (60, 100, .07)}


@dataclass(frozen=True)
class VideoStyleIdentity:
    typography: str
    palette: str


def video_style_identity(category):
    return {
        'product-tech': VideoStyleIdentity('TECH', 'TECH_CYAN'),
        'educational-tutorial': VideoStyleIdentity('CLEAN', 'MOTIVATION_GOLD'),
        'gaming-stream': VideoStyleIdentity('IMPACT', 'IMPACT_RED'),
        'social-entertainment': VideoStyleIdentity('BOLD_SOCIAL', 'SOCIAL_MAGENTA'),
        'cinematic-story': VideoStyleIdentity('CINEMATIC', 'EDITORIAL_CREAM'),
    }.get(category, VideoStyleIdentity('EDITORIAL', 'WARM_WHITE'))


def compose_style(intent, plan, identity, video, base_style, base_layout,
                  prev_animation=None, anim_run=0):
    """Return concrete style/layout/policy plus inspectable vocabulary choices.

    base_style must be the resolved MVP style. The video identity is selected
    once by the caller, never randomized per caption. Geometry is measured by
    the existing engine before accepting a composed style.

    prev_animation: animation key chosen for the immediately preceding caption,
        or None.
    anim_run: number of consecutive captions already using prev_animation (1
        means the previous caption used it once, 2 means it appeared twice in a
        row, etc.). A repeat is allowed when anim_run == 1 (A→A is fine).
        The alternate is chosen when anim_run >= 2 (would be the 3rd identical),
        preventing A→A→A without forcing A→B→A→B ping-pong.
    """
    def fallback(reason):
        return base_style, base_layout, CaptionCompositionPolicy(), {
            'fallback': True, 'reason': reason, 'candidate': 'MVP_inline',
        }

    if (not isinstance(intent, CreativeCaptionIntent)
            or not isinstance(intent.mode, Mode)
            or not isinstance(intent.intensity, VisualIntensity)
            or intent.fallback_used or not plan.caption.words
            or not isinstance(identity, VideoStyleIdentity)
            or identity.typography not in TYPOGRAPHY or identity.palette not in PALETTES):
        return fallback('invalid identity or intent')
    span = intent.emphasis_span
    if span and (len(span) > 3 or span != tuple(range(span[0], span[-1]+1))
                 or span[0] < 0 or span[-1] >= len(plan.caption.words)):
        return fallback('invalid semantic span')
    typography, palette = identity.typography, identity.palette
    composition = intent.composition
    placement = 'bottom-center-safe'
    if intent.mode is Mode.NEUTRAL:
        # Preserve video primary font identity; suppress its expressive hero.
        animation, speed, opening, glow = 'SOFT_FADE', 'SOFT', 'CLEAN', 'NONE'
        palette, span, composition = 'WARM_WHITE', (), CaptionComposition.INLINE
    elif intent.mode is Mode.EMPHASIS:
        animation = 'PHRASE_LAND' if len(span) >= 2 else 'FADE_UP'
        speed, opening, glow = 'NORMAL', 'SOFT', 'SOFT'
        if composition not in (CaptionComposition.INLINE, CaptionComposition.TWO_LINE_BALANCED):
            composition = CaptionComposition.INLINE
    elif intent.mode is Mode.PUNCH:
        short = len(plan.caption.words) <= 2
        animation = 'IMPACT_POP' if short else 'SNAP_IN'
        speed, opening, glow = ('IMPACT' if short else 'FAST'), 'IMPACT', 'IMPACT'
        composition = CaptionComposition.INLINE
        if short:
            placement, span = 'center', tuple(range(len(plan.caption.words)))
    else:
        animation = 'PHRASE_LAND' if len(span) >= 2 else 'GENTLE_SCALE'
        speed, opening, glow = 'SOFT', 'SOFT', 'DIFFUSE'
    # Run-length scheduler: allow one repeat (A→A), break on the third
    # identical animation (A→A→A → A→A→B). Never randomizes — always the
    # same alternate for (animation, run) pair, preserving determinism.
    _ALTERNATES = {
        'SOFT_FADE':    'FADE_UP',
        'FADE_UP':      'SOFT_FADE',
        'PHRASE_LAND':  'FADE_UP',
        'SNAP_IN':      'IMPACT_POP',
        'IMPACT_POP':   'SNAP_IN',
        'GENTLE_SCALE': 'PHRASE_LAND',
    }
    if prev_animation is not None and animation == prev_animation and anim_run >= 2:
        alternate = _ALTERNATES.get(animation)
        if alternate and alternate in ANIMATIONS:
            animation = alternate
    try:
        # Do not multiply the already resolved MVP preset size a second time.
        style = apply_caption_style_preset(base_style, TYPOGRAPHY[typography])
    except (ValueError, FileNotFoundError):
        return fallback('typography unavailable')
    scale, shift, hero_start, phrase = ANIMATIONS[animation]
    open_scale, open_shift = OPENINGS[opening]
    enter_ms, word_ms = SPEEDS[speed]
    alpha, hero_alpha, blur = GLOWS[glow]
    base, accent = PALETTES[palette]
    neutral = intent.mode is Mode.NEUTRAL
    style = replace(style, font_size=base_style.font_size,
        uppercase=False, font_color=base, highlight_color=accent,
        editorial_word_limit=0 if neutral else max(1, len(span)),
        editorial_scale=min(style.editorial_scale, 1.36),
        white_glow_enabled=glow != 'NONE', white_glow_alpha=alpha,
        white_glow_highlight_alpha=hero_alpha, white_glow_blur_ratio=blur,
        caption_enter_enabled=True,
        caption_enter_scale_start=min(scale, open_scale),
        caption_enter_y_offset_ratio=max(shift, open_shift),
        caption_enter_duration_ms=0 if animation == 'SNAP_IN' else enter_ms,
        word_reveal_duration_ms=0 if animation == 'SNAP_IN' else word_ms,
        highlight_reveal_duration_ms=0 if animation == 'SNAP_IN' else word_ms,
        highlight_reveal_scale_start=hero_start,
        perceptual_word_offset_ms=30, speech_anchored_reveal=True,
        opening_fade_duration_ms=0)
    layout = replace(base_layout, position=placement, max_lines=2)
    policy = CaptionCompositionPolicy(composition=composition, hero_span=span,
        hero_uppercase=intent.mode is Mode.PUNCH and len(plan.caption.words)<=2,
        phrase_accumulate=phrase and len(span)>=2)
    from ..._4_layout.layout import LayoutEngine
    engine = LayoutEngine(video, style, layout, policy)
    engine.build_dynamic_states([plan])
    diag = engine.get_composition_diagnostics(plan)
    if diag is None or len(diag.resolved_lines)>2:
        return fallback('composed caption exceeds two lines')
    left, top, right, bottom = diag.layout_bbox
    if (left < layout.margin_x or right > video.width-layout.margin_x
            or top < layout.margin_y or bottom > video.height-layout.margin_y):
        return fallback('composed caption exceeds safe bounds')
    return style, layout, policy, dict(candidate='STYLE_COMPOSER_V1', fallback=False,
        video_identity=vars(identity), typography=typography, animation=animation,
        speed=speed, opening=opening, palette=palette, glow=glow,
        composition=composition.value, placement=placement, semantic_span=list(span),
        intent=intent.to_dict(), resolved_lines=list(diag.resolved_lines))
