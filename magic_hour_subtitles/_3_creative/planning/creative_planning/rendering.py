"""Compile validated creative intent into the existing measured layout and renderer."""
from dataclasses import replace
import unicodedata

from ...._4_layout.caption_composition import CaptionComposition, CaptionCompositionPolicy
from ...._4_layout.layout import LayoutEngine, POSITION_ANCHORS
from ....core.contracts import CaptionStyleMode
from ....core.models import Placement, PlacementPlan, ResolvedCaptionLine
from ...style.renderer_style_defaults import DYNAMIC_STYLE_DEFAULTS, resolve_style_fonts
from ...typography.typography import FONT_REGISTRY, FontPair, load_font
from .contracts import ANCHORS
from .context import observations_for_caption


def _legible_color(value):
    # A black stroke supplies contrast against bright footage; avoid dark ink.
    rgb = [int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in rgb]
    luminance = sum(a * b for a, b in zip(linear, (.2126, .7152, .0722)))
    return value if (luminance + .05) / .05 >= 4.5 else "#FFFFFF"


def compile_treatment(treatment, original, base, *, manual_style=False):
    first = treatment.lines[0]
    accent = FONT_REGISTRY[first.keyword_font]
    pair = FontPair("contextual", "Contextual", first.primary_font, first.keyword_font,
                    highlight_scale=first.keyword_scale / (accent.optical_scale * DYNAMIC_STYLE_DEFAULTS.highlight_scale_multiplier))
    style = base if manual_style else resolve_style_fonts(replace(
        base, font_pair=pair, font_color=_legible_color(first.primary_color),
        highlight_color=_legible_color(first.keyword_color),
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
    from ...motion.motion_style_plan import resolve_motion_style_plan
    motion_plan = resolve_motion_style_plan(original, style, is_creative_engine=False)
    plan = replace(
        original,
        treatment_plan=None,
        dynamic_hero_index=treatment.emphasis[0] if treatment.emphasis else None,
        motion_style_plan=motion_plan,
    )
    policy = CaptionCompositionPolicy(composition=CaptionComposition.INLINE,
                                       hero_span=treatment.emphasis, hero_uppercase=treatment.uppercase)
    if style.caption_style_mode is not CaptionStyleMode.DYNAMIC:
        raise ValueError("Line typography requires production dynamic rendering")
    for line in treatment.lines:
        for i in range(line.word_start, line.word_end):
            key = line.keyword_font if i in treatment.emphasis else line.primary_font
            path = str(FONT_REGISTRY[key].path)
            font = load_font(path, 32)
            missing = bytes(font.getmask(chr(0x10FFFF)))
            text = original.caption.words[i].text
            if treatment.uppercase and i in treatment.emphasis:
                text = text.upper()
            for char in text:
                if char.isspace() or unicodedata.category(char).startswith("M"):
                    continue
                if bytes(font.getmask(char)) == missing:
                    raise ValueError("Selected font lacks required glyphs")
    return plan, style, policy


def apply_treatments(plans, treatments, baseline_states, baseline_placements, video, base, layout,
                     *, manual_style=False, observations=(), analyses=()):
    """Measure independent creative geometry; preserve each rejected baseline caption."""
    by_plan = {id(p.caption_plan): p for p in baseline_placements}
    accepted, rejected, adjusted, generated, replacements = set(), [], [], [], {}
    for index, treatment in treatments.items():
        original = plans[index]
        adjustment = None
        try:
            plan, style, policy = compile_treatment(treatment, original, base, manual_style=manual_style)
            resolved = tuple(ResolvedCaptionLine(
                line.word_start, line.word_end,
                str(FONT_REGISTRY[line.primary_font].path), str(FONT_REGISTRY[line.keyword_font].path),
                line.primary_scale, line.keyword_scale,
                _legible_color(line.primary_color), _legible_color(line.keyword_color),
                line.alignment) for line in treatment.lines)
            if manual_style:
                resolved = tuple(replace(line, primary_font_path=style.font_path,
                    keyword_font_path=style.editorial_font_path or style.font_path,
                    primary_scale=style.normal_scale, keyword_scale=style.editorial_scale,
                    primary_color=style.font_color, keyword_color=style.highlight_color) for line in resolved)
            engine = LayoutEngine(video, style, layout, composition_policy=policy, resolved_lines=resolved)
            prior = by_plan.get(id(original))
            if prior is None:
                raise ValueError("No verified baseline placement")
            if treatment.anchor not in ANCHORS:
                raise ValueError("Unsafe semantic anchor")
            width, height = engine.measure_dynamic_caption(plan)
            mx, my = max(1, layout.margin_x), max(1, layout.margin_y)
            if width > video.width - 2 * mx or height > video.height - 2 * my:
                available_width = video.width - 2 * mx
                available_height = video.height - 2 * my
                factor = min(available_width / width, available_height / height) * 0.98
                fitted_lines = tuple(replace(
                    line,
                    primary_scale=max(0.65, line.primary_scale * factor),
                    keyword_scale=max(0.65, line.keyword_scale * factor),
                ) for line in resolved)
                if fitted_lines != resolved:
                    fitted_engine = LayoutEngine(
                        video, style, layout,
                        composition_policy=policy,
                        resolved_lines=fitted_lines,
                    )
                    fitted_width, fitted_height = fitted_engine.measure_dynamic_caption(plan)
                    if fitted_width <= available_width and fitted_height <= available_height:
                        engine = fitted_engine
                        resolved = fitted_lines
                        width, height = fitted_width, fitted_height
                        adjustment = dict(
                            caption_id=index,
                            adjustment="scale_to_safe_region",
                            scale_factor=round(factor, 4),
                        )
                if width > available_width or height > available_height:
                    raise ValueError("Creative geometry exceeds safe region")
            name = treatment.anchor.lower().replace("_", "-")
            x = mx if "left" in name else video.width - mx - width if "right" in name else (video.width-width)//2
            middle = name == "center" or "middle" in name
            fraction = POSITION_ANCHORS.get(treatment.anchor, POSITION_ANCHORS["center" if middle else "bottom-center-safe"])
            y = round(video.height * fraction - height / 2)
            y = max(my, min(y, video.height - my - height))
            placement = Placement(treatment.anchor, x, y, width, height)
            bbox = engine.measure_final_visual_bbox(plan, placement)
            dx = max(0, mx-bbox[0]) - max(0, bbox[2]-(video.width-mx))
            dy = max(0, my-bbox[1]) - max(0, bbox[3]-(video.height-my))
            if dx or dy:
                placement = replace(placement, x=placement.x+dx, y=placement.y+dy)
                bbox = engine.measure_final_visual_bbox(plan, placement)
            if not (mx <= bbox[0] < bbox[2] <= video.width-mx and my <= bbox[1] < bbox[3] <= video.height-my):
                raise ValueError("Creative ink exceeds safe margins")
            for observation in observations_for_caption(observations, original.caption.start, original.caption.end):
                for region in observation["protected_regions"]:
                    left, top, right, bottom = region[0]*video.width, region[1]*video.height, region[2]*video.width, region[3]*video.height
                    if min(bbox[2], right) > max(bbox[0], left) and min(bbox[3], bottom) > max(bbox[1], top):
                        raise ValueError("Creative text overlaps a VLM-protected region")
            if analyses:
                from ...placement.placement import region_score
                ink = Placement(placement.name, bbox[0], bbox[1], bbox[2]-bbox[0], bbox[3]-bbox[1])
                frames = [f for f in analyses if original.caption.start <= f.timestamp <= original.caption.end]
                if not frames:
                    frames = [min(analyses, key=lambda f: abs(f.timestamp-original.caption.start))]
                for frame in frames:
                    for occupancy in (frame.person_map, frame.foreground_map):
                        if occupancy is not None and region_score(occupancy, ink, video) > .05:
                            raise ValueError("Creative ink overlaps protected visual occupancy")
            states = engine.build_dynamic_states([plan], [PlacementPlan(plan, placement)])
            end = plans[index+1].caption.start if index+1 < len(plans) else video.duration
            cuts = [f.timestamp for f in analyses if f.scene_cut and original.caption.end <= f.timestamp < end]
            if cuts:
                end = min(cuts)
            states = [replace(s, end=min(s.end, end), visual_style=style)
                      for s in states if s.start < min(s.end, end)]
            from ...._5_render.renderer import SubtitleRenderer
            renderer = SubtitleRenderer(video, style)
            for state in states:
                renderer.render(state)
            generated.extend(states)
            accepted.add(index)
            if adjustment is not None:
                adjusted.append(adjustment)
            replacements[id(original)] = replace(prior, placement=placement)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
            err_msg = str(exc)
            rejection_type = "other"
            if "protected visual occupancy" in err_msg:
                rejection_type = "protected_occupancy"
            elif "VLM-protected region" in err_msg:
                rejection_type = "protected_region"
            elif "safe margins" in err_msg:
                rejection_type = "safe_margin"
            elif "safe region" in err_msg:
                rejection_type = "safe_region"
            elif "required glyphs" in err_msg:
                rejection_type = "missing_glyph"
            elif "anchor" in err_msg:
                rejection_type = "unsafe_anchor"
            elif "baseline placement" in err_msg:
                rejection_type = "missing_baseline"
            rejected.append(dict(caption_id=index, error=err_msg, rejection_type=rejection_type))
    # Source timeline ownership is caption-based, not text matching.
    remaining = [s for s in baseline_states if not any(
        plans[i].caption.start <= s.start < (plans[i+1].caption.start if i+1 < len(plans) else video.duration)
        for i in accepted)]
    states = sorted(remaining + generated, key=lambda s: s.start)
    placements = [replacements.get(id(p.caption_plan), p) for p in baseline_placements]
    return states, placements, dict(
        applied=sorted(accepted), rejected=rejected, adjusted=adjusted
    )
