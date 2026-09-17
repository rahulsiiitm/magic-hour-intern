"""Reference-derived short podcast policy; no rendering or long-form ownership.

See docs/podcast-short-form/README.md for observations versus design choices.
"""

from src._3_creative.style.caption_style_presets import CaptionStylePreset, CaptionStylePresetName, resolve_caption_style_preset
from src._3_creative.style.style_profiles import ContentCategory, PodcastFormat
from dataclasses import replace
import re

from src._4_layout.caption_composition import CaptionComposition, CaptionCompositionPolicy
from src._4_layout.layout import LayoutEngine, POSITION_ANCHORS
from src.core.models import CaptionPlan, Placement, PlacementPlan, StyleConfig, SubtitleState
from src._3_creative.style.styles import resolve_style_fonts, MAGIC_HOUR_STYLE_V3
from src._3_creative.typography.typography import FontPair, FONT_REGISTRY


EDITORIAL_PRESETS = frozenset({
    CaptionStylePresetName.PODCAST_SHORT_EDITORIAL,
    CaptionStylePresetName.PODCAST_SHORT_CALLIGRAPHY,
    CaptionStylePresetName.PODCAST_SHORT_SIGNATURE,
})

# Semantic cues select emphasis, not font rotation or a source-specific transcript.
IMPACT_WORDS = frozenset({
    "possible", "impossible", "never", "always", "nothing", "everything",
    "real", "truth", "change", "believe", "power", "enough", "stop", "start",
})
CONNECTIVES = frozenset({"a", "an", "the", "is", "are", "was", "to", "of", "and", "or", "in", "it", "that", "this", "i", "we", "you", "can", "be", "my", "your", "am"})
SCRIPT_CUES = frozenset({"because", "sometimes", "imagine", "remember"})


def editorial_treatment(plan: CaptionPlan, base: StyleConfig):
    """Resolve one coherent composition before any words are revealed."""
    tokens = [re.sub(r"[^\w']", "", w.text.lower()) for w in plan.caption.words]
    impact = [i for i, token in enumerate(tokens) if token in IMPACT_WORDS]
    script_cue = next((i for i, token in enumerate(tokens) if token in SCRIPT_CUES), None)
    if script_cue is not None:
        impact = []
    
    # Respect canonical primary_span if already resolved by semantic engine
    if plan.primary_span and len(plan.primary_span) <= 3:
        hero = plan.primary_span[0]
        hero_span = plan.primary_span
    else:
        hero = impact[-1] if impact else plan.v3_hero_index
        if script_cue is not None:
            hero = script_cue
        if hero is None or not 0 <= hero < len(tokens) or tokens[hero] in CONNECTIVES:
            candidates = [i for i, token in enumerate(tokens) if token and token not in CONNECTIVES]
            hero = candidates[-1] if candidates else None
        hero_span = (hero,) if hero is not None else ()

    if hero is None:
        return plan, base, CaptionCompositionPolicy(), "quiet"

    # Short complete statements land as one bold block; longer ideas put the
    # emphasized ending on its own line. Source word order is never changed.
    statement = bool(impact) and len(tokens) <= 2
    highlight_font = "manrope_extra_bold" if impact else base.font_pair.highlight_font
    # Pair scales are the source of truth when LayoutEngine/Renderer resolve
    # fonts again; a StyleConfig-only scale would be silently recalculated.
    target_scale = 1.65 if impact else 1.95
    pair = FontPair("short-editorial-impact" if impact else base.font_pair.key,
                    "Short editorial", "manrope_extra_bold", highlight_font,
                    highlight_scale=target_scale / (MAGIC_HOUR_STYLE_V3.highlight_scale_multiplier * FONT_REGISTRY[highlight_font].optical_scale))
    style = resolve_style_fonts(replace(
        base, font_pair=pair,
        highlight_color="#EADC52" if impact and not statement else "#FFF9EF",
        editorial_scale=1.42 if impact else base.editorial_scale,
        uppercase=statement,
        caption_enter_y_offset_ratio=0.0,
        highlight_tracking_em=-0.035 if impact else 0.0,
    ))
    composition = (CaptionComposition.HERO_SECOND_LINE
                   if not statement and hero > 0 and len(tokens) >= 2 and hero == len(tokens) - 1
                   else CaptionComposition.INLINE)
    if script_cue == 0 and len(tokens) > 1:
        composition = CaptionComposition.HERO_CENTERED
    policy = CaptionCompositionPolicy(
        composition=composition, hero_span=hero_span,
        hero_uppercase=bool(impact) and not statement, line_gap_multiplier=.85,
    )
    return replace(plan, v3_hero_index=hero, primary_span=hero_span), style, policy, "statement" if statement else "impact" if impact else "script"


def build_editorial_states(plans, video, base, layout):
    """Compose centered short captions using the production layout and renderer.

    Each measured placement is fixed for the entire phrase. Per-state styles
    carry the exact fonts used to measure it into the normal compositor.
    """
    states: list[SubtitleState] = []
    placements: list[PlacementPlan] = []
    treatments = []
    for index, original in enumerate(plans):
        plan, style, policy, treatment = editorial_treatment(original, base)
        engine = LayoutEngine(video, style, layout, composition_policy=policy)
        # Fit complete phrases, including script flourishes, before rendering.
        # Scale the whole treatment, not individual words during reveal.
        for _ in range(12):
            width, height = engine.measure_dynamic_caption(plan)
            if (width <= video.width - 2 * engine.layout.margin_x
                    and height <= video.height * .40
                    and engine.dynamic_line_count(plan) <= layout.max_lines):
                break
            style = replace(style, font_size=max(12, round(style.font_size * .90)))
            engine = LayoutEngine(video, style, layout, composition_policy=policy)
        else:
            raise ValueError(f"Short caption cannot fit within frame: {original.caption.text!r}")
        anchor = POSITION_ANCHORS.get(layout.position, .50)
        x = round((video.width - width) / 2)
        y = round(video.height * anchor - height / 2)
        y = max(engine.layout.margin_y, min(y, video.height - engine.layout.margin_y - height))
        placement = Placement(layout.position, x, y, width, height, text_alignment="center")
        # Renderer ink, including overhang and shadow, must fit the frame too.
        bbox = engine.measure_final_visual_bbox(plan, placement)
        dx = max(0, -bbox[0]) + min(0, video.width - bbox[2])
        dy = max(0, -bbox[1]) + min(0, video.height - bbox[3])
        placement = replace(placement, x=placement.x + dx, y=placement.y + dy)
        bbox = engine.measure_final_visual_bbox(plan, placement)
        if not (0 <= bbox[0] < bbox[2] <= video.width and 0 <= bbox[1] < bbox[3] <= video.height):
            raise ValueError(f"Short caption ink exceeds frame: {original.caption.text!r}")
        rendered = engine.build_dynamic_states([plan], [PlacementPlan(plan, placement)])
        next_start = plans[index + 1].caption.start if index + 1 < len(plans) else video.duration
        states.extend(replace(s, end=min(s.end, next_start), visual_style=style)
                      for s in rendered if s.start < min(s.end, next_start))
        placements.append(PlacementPlan(original, placement, change_reason="short-editorial-fixed"))
        treatments.append({"text": original.caption.text, "treatment": treatment,
                           "font": style.font_pair.highlight_font,
                           "composition": engine.get_composition_diagnostics(plan).to_dict(),
                           "visual_bbox": bbox,
                           "anchor": placement.name, "x": placement.x, "y": placement.y})
    return states, placements, treatments


def select_short_form_preset(
    category: ContentCategory | None,
    podcast_format: PodcastFormat | None,
    *,
    is_v3: bool,
    manual_preset: CaptionStylePreset | str | None = None,
) -> CaptionStylePreset | None:
    """Use format routing after classification and preserve explicit typography."""
    if not is_v3 or manual_preset is not None or podcast_format is not PodcastFormat.SHORT_CLIP:
        return None
    if category in (ContentCategory.PODCAST_INTERVIEW, ContentCategory.TALKING_HEAD):
        return resolve_caption_style_preset(CaptionStylePresetName.PODCAST_SHORT_EDITORIAL)
    return None
