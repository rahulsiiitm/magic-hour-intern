"""Compile validated creative intent into the existing measured layout and renderer."""
from dataclasses import replace
import unicodedata

from ..caption_composition import CaptionComposition, CaptionCompositionPolicy
from ..layout import LayoutEngine
from ..models import PlacementPlan
from ..styles import MAGIC_HOUR_STYLE_V3, resolve_style_fonts
from ..typography import FONT_REGISTRY, FontPair, load_font


def _legible_color(value):
    # A black stroke supplies contrast against bright footage; avoid dark ink.
    rgb = [int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in rgb]
    luminance = sum(a * b for a, b in zip(linear, (.2126, .7152, .0722)))
    return value if (luminance + .05) / .05 >= 4.5 else "#FFFFFF"


def compile_treatment(treatment, original, base, *, manual_style=False):
    accent = FONT_REGISTRY[treatment.accent_font]
    pair = FontPair("contextual", "Contextual", treatment.body_font, treatment.accent_font,
                    highlight_scale=treatment.scale / (accent.optical_scale * MAGIC_HOUR_STYLE_V3.highlight_scale_multiplier))
    style = base if manual_style else resolve_style_fonts(replace(
        base, font_pair=pair, font_color=_legible_color(treatment.body_color),
        highlight_color=_legible_color(treatment.accent_color),
        uppercase=False, primary_tracking_em=0, highlight_tracking_em=0,
        outline_width=1, outline_alpha=200, outline_color="#000000",
        white_glow_enabled=False, caption_enter_y_offset_ratio=0,
        caption_enter_scale_start=1.0,
        word_reveal_duration_ms=0 if treatment.animation == "none" else 100,
        highlight_reveal_duration_ms=0 if treatment.animation == "none" else 160,
        highlight_reveal_scale_start=.94 if treatment.animation == "emphasis" else 1.0,
        caption_enter_enabled=treatment.animation != "none",
        creative_accent_roles=(),
    ))
    plan = replace(original, treatment_plan=None, v3_hero_index=treatment.emphasis[0] if treatment.emphasis else None)
    policy = CaptionCompositionPolicy(composition=CaptionComposition(treatment.composition),
                                       hero_span=treatment.emphasis, hero_uppercase=treatment.uppercase)
    for i, word in enumerate(original.caption.words):
        path = style.editorial_font_path if i in treatment.emphasis else style.font_path
        font = load_font(path, 32)
        missing = bytes(font.getmask(chr(0x10FFFF)))
        for char in word.text:
            if char.isspace() or unicodedata.category(char).startswith("M"):
                continue
            if bytes(font.getmask(char)) == missing:
                raise ValueError("Selected font lacks required glyphs")
    return plan, style, policy


def apply_treatments(plans, treatments, baseline_states, baseline_placements, video, base, layout,
                     *, manual_style=False, observations=()):
    """Retain baseline placement envelopes; reject incompatible model geometry.

    Long-form anchors remain owned by its safety planner. A model suggestion can
    be accepted only when it agrees with that planner; it cannot teleport text.
    """
    by_plan = {id(p.caption_plan): p for p in baseline_placements}
    accepted, rejected, generated, replacements = set(), [], [], {}
    for index, treatment in treatments.items():
        original = plans[index]
        try:
            plan, style, policy = compile_treatment(treatment, original, base, manual_style=manual_style)
            engine = LayoutEngine(video, style, layout, composition_policy=policy)
            prior = by_plan.get(id(original))
            if prior is None:
                raise ValueError("No verified baseline placement")
            target = prior.placement
            # Center aliases are equivalent; every other change needs the
            # upstream category planner to establish a safe placement first.
            equivalent = {"center", "CENTER_MIDDLE"}
            if treatment.anchor != target.name and not {treatment.anchor, target.name} <= equivalent:
                raise ValueError("Placement preference conflicts with category or manual policy")
            for _ in range(8):
                width, height = engine.measure_dynamic_caption(plan)
                if width <= target.width and height <= target.height and engine.dynamic_line_count(plan) <= layout.max_lines:
                    break
                style = replace(style, font_size=max(12, round(style.font_size * .9)))
                engine = LayoutEngine(video, style, layout, composition_policy=policy)
            else:
                raise ValueError("Creative composition does not fit baseline safe envelope")
            placement = replace(target, x=target.x + (target.width - width) // 2,
                                y=target.y + (target.height - height) // 2, width=width, height=height)
            bbox = engine.measure_final_visual_bbox(plan, placement)
            if not (0 <= bbox[0] < bbox[2] <= video.width and 0 <= bbox[1] < bbox[3] <= video.height):
                raise ValueError("Creative ink exceeds frame")
            # Only use nearby visual evidence, never extrapolate a distant frame.
            for observation in observations:
                if original.caption.start - .5 <= observation["timestamp"] <= original.caption.end + .5:
                    for region in observation["protected_regions"]:
                        left, top, right, bottom = region[0]*video.width, region[1]*video.height, region[2]*video.width, region[3]*video.height
                        if min(bbox[2], right) > max(bbox[0], left) and min(bbox[3], bottom) > max(bbox[1], top):
                            raise ValueError("Creative text overlaps a VLM-protected region")
            states = engine.build_dynamic_states([plan], [PlacementPlan(plan, placement)])
            end = plans[index+1].caption.start if index+1 < len(plans) else video.duration
            generated.extend(replace(s, end=min(s.end, end), visual_style=style)
                             for s in states if s.start < min(s.end, end))
            accepted.add(index)
            replacements[id(original)] = replace(prior, placement=placement)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            rejected.append(dict(caption_id=index, error=str(exc)))
    # Source timeline ownership is caption-based, not text matching.
    remaining = [s for s in baseline_states if not any(
        plans[i].caption.start <= s.start < (plans[i+1].caption.start if i+1 < len(plans) else video.duration)
        for i in accepted)]
    states = sorted(remaining + generated, key=lambda s: s.start)
    placements = [replacements.get(id(p.caption_plan), p) for p in baseline_placements]
    return states, placements, dict(applied=sorted(accepted), rejected=rejected)
