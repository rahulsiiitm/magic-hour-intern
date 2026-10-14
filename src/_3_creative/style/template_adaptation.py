"""Deterministic manual adaptation before measurement and plan finalization."""
from dataclasses import replace
from math import ceil, floor

from src.core.models import ExpressionType
from ..planning.caption_analysis import V3_HERO_REJECT
from ..semantics.phrase_prominence import resolve_phrase_prominence, clean_token, STOPWORDS
from ..palette.palette_registry import resolve_palette


MANUAL_TEMPLATE_HORIZONTAL_INSET_RATIO = .08


def apply_template_execution_settings(style, layout, template, video_info=None, *, platform=None):
    """Resolve reusable palette/layout controls, never source-derived styling.

    ``platform`` names a vertical-feed safe area (tiktok/reels/shorts); None
    satisfies all of them. Reading-line and kinetic templates consume it.
    """
    if template.listed and video_info is not None:
        # Resolve the usable canvas before chunk fitting, row measurement and
        # placement. Final Layer 4 approval budgets visible ink/support inside
        # this same inset. Stronger portrait/platform/user margins still win.
        layout = replace(layout, margin_x=max(layout.margin_x,
            ceil(video_info.width * MANUAL_TEMPLATE_HORIZONTAL_INSET_RATIO)))
    if (template.reading_line_placement or template.kinetic_grammar) and video_info is not None:
        from .presets import resolve_platform_safe_area
        area = resolve_platform_safe_area(platform, video_info.width, video_info.height)
        # Centered text needs symmetric clearance from the wider side inset
        # (the action rail), so wrapping and fitting see the true canvas.
        rail = ceil(video_info.width * max(area.left, area.right))
        # Pastor's headline spans the whole platform-safe width, not the
        # narrower generic portrait margin.
        layout = replace(layout, margin_x=rail if template.stressed_headline_grammar
                         and video_info.height > video_info.width else max(layout.margin_x, rail))
    style = replace(style, text_blend_mode=template.text_blend_mode)
    if template.palette_id is not None:
        palette = resolve_palette(template.palette_id)
        style = replace(style, font_color=palette.primary, highlight_color=palette.accent,
                        white_glow_color=palette.glow_rgb)
    if template.accent_active_only:
        style = replace(style, normal_scale=1.,
                        active_scale_delta=0., creative_accent_roles=(),
                        accent_active_only=True, opening_fade_duration_ms=0,
                        black_glow_enabled=False, optical_core_glow_enabled=False)
    if template.max_lines is not None:
        layout = replace(layout, max_lines=min(layout.max_lines, template.max_lines))
    if template.quiet_typography:
        size_cap = max(24, min(36, round(min(video_info.width, video_info.height) * .035))) if video_info else 36
        style = replace(style, font_size=min(size_cap, max(24, round(style.font_size))),
                        normal_scale=1., active_scale_delta=0.,
                        creative_accent_roles=(), numeric_font_path=style.font_path,
                        opening_fade_duration_ms=0, black_glow_enabled=False,
                        optical_core_glow_enabled=False, accent_active_only=False)
        layout = replace(layout, min_scale=1., max_scale=1.)
    if template.kinetic_grammar or template.handwritten_grammar or template.stressed_headline_grammar:
        style = replace(style, normal_scale=1., active_scale_delta=0.,
                        creative_accent_roles=(), opening_fade_duration_ms=0,
                        black_glow_enabled=False, optical_core_glow_enabled=False,
                        accent_active_only=False)
        # The grammar may have support/hero/support rows even when the caller
        # supplied the ordinary two-line default. All rows remain measured.
        layout = replace(layout, max_lines=3)
    if template.kinetic_grammar:
        # Redline builds land on speech onset, including very short first words.
        # This changes visual reveal only; canonical word times are untouched.
        # Clean type: no outline and no backing box; the existing soft shadow
        # separates text from the frame.
        style = replace(style, perceptual_word_offset_ms=0,
                        neutral_accent_punctuation=True,
                        outline_width=0, outline_alpha=0,
                        backplate_enabled=False, backplate_alpha=0)
    if template.stressed_headline_grammar:
        # Redline's onset-locked reveal and clean type (soft shadow only);
        # colors and roles are sealed per word, so punctuation keeps its word's color.
        style = replace(style, perceptual_word_offset_ms=0, numeric_font_path=style.font_path,
                        white_glow_enabled=False, outline_width=0, outline_alpha=0,
                        backplate_enabled=False, backplate_alpha=0)
        if video_info is not None and video_info.width > video_info.height:
            from .stressed_headline_treatments import LANDSCAPE_SUPPORT_GROWTH
            style = replace(style, font_size=round(style.font_size * LANDSCAPE_SUPPORT_GROWTH))
    if template.handwritten_grammar:
        style = replace(style, outline_width=0, outline_alpha=0,
                        numeric_font_path=style.font_path,
                        backplate_padding_ratio=.04, backplate_radius_ratio=.05)
        layout = replace(layout, max_scale=1.)
    if template.stack_grammar:
        style = replace(style, normal_scale=1., active_scale_delta=0.,
                        creative_accent_roles=(), numeric_font_path=style.font_path,
                        opening_fade_duration_ms=0, black_glow_enabled=False,
                        optical_core_glow_enabled=False, accent_active_only=False,
                        highlight_color=style.font_color, shadow_alpha=0,
                        outline_width=0, outline_alpha=0, white_glow_enabled=False,
                        backplate_enabled=False, backplate_alpha=0)
        layout = replace(layout, max_lines=4, max_scale=1.)
    if template.rail_grammar:
        style = replace(style, normal_scale=1., active_scale_delta=0.,
                        creative_accent_roles=(), opening_fade_duration_ms=0,
                        black_glow_enabled=False, optical_core_glow_enabled=False,
                        white_glow_enabled=False, accent_active_only=False,
                        highlight_color=style.font_color, numeric_font_path=style.font_path,
                        font_size=min(style.font_size,64))
        layout = replace(layout, max_lines=4, max_scale=1.)
    if template.font_height_ratio is not None and video_info is not None:
        # Fixed reference size (CSS cqh): no auto-shrink or scale range.
        ratio = template.font_height_ratio
        if template.landscape_font_height_ratio is not None and video_info.width > video_info.height:
            ratio = template.landscape_font_height_ratio
        size = max(1, round(video_info.height * ratio))
        style = replace(style, font_size=size,
                        shadow_offset=max(0, round(size * template.preset.shadow_offset_ratio)),
                        shadow_blur=round(size * template.preset.shadow_blur_ratio, 2))
        layout = replace(layout, min_scale=1., max_scale=1.)
    if template.balanced_row_width_ratio is not None:
        # One face and color per block; size alone marks a selected word.
        # Words reveal on their own onset; no outline, core glow or backing.
        style = replace(style, normal_scale=1., active_scale_delta=0.,
                        creative_accent_roles=(), numeric_font_path=style.font_path,
                        opening_fade_duration_ms=0, accent_active_only=False,
                        optical_core_glow_enabled=False, perceptual_word_offset_ms=0,
                        resolved_font_tracking=True, outline_width=0, outline_alpha=0,
                        backplate_enabled=False, backplate_alpha=0)
        # The reference row limit holds in portrait as well.
        layout = replace(layout, max_lines=template.max_lines or layout.max_lines)
    if template.anchor_word_grammar:
        # Faces, sizes and rows are sealed per word; only the small words'
        # soft shadow supports the type (no outline, glow or backing).
        style = replace(style, normal_scale=1., active_scale_delta=0.,
                        creative_accent_roles=(), numeric_font_path=style.font_path,
                        opening_fade_duration_ms=0, accent_active_only=False,
                        optical_core_glow_enabled=False, black_glow_enabled=False,
                        white_glow_enabled=False, perceptual_word_offset_ms=0,
                        outline_width=0, outline_alpha=0,
                        backplate_enabled=False, backplate_alpha=0)
        layout = replace(layout, max_lines=template.max_lines or layout.max_lines)
    if template.isolated_word_grammar:
        # Faces, sizes and rows are sealed per word; the drop shadow over the
        # wide black haze (preset) is the only support (no outline or backing).
        style = replace(style, normal_scale=1., active_scale_delta=0.,
                        creative_accent_roles=(), numeric_font_path=style.font_path,
                        opening_fade_duration_ms=0, accent_active_only=False,
                        optical_core_glow_enabled=False, white_glow_enabled=False,
                        perceptual_word_offset_ms=0, outline_width=0, outline_alpha=0,
                        backplate_enabled=False, backplate_alpha=0)
        layout = replace(layout, max_lines=template.max_lines or layout.max_lines)
        if video_info is not None:
            # Left-aligned at 6% of the width: only the platform's left inset
            # bounds the left edge (the symmetric centered-text margin would push
            # the block right). The right inset is kept by row wrapping and the
            # reading-line planner instead.
            from .presets import resolve_platform_safe_area
            area = resolve_platform_safe_area(platform, video_info.width, video_info.height)
            layout = replace(layout, margin_x=ceil(video_info.width * area.left))
    if template.script_word_grammar:
        # Faces and sizes are sealed per word; the preset's black glow is the
        # only support (no outline, core glow or backing).
        style = replace(style, normal_scale=1., active_scale_delta=0.,
                        creative_accent_roles=(), numeric_font_path=style.font_path,
                        opening_fade_duration_ms=0, accent_active_only=False,
                        optical_core_glow_enabled=False,
                        perceptual_word_offset_ms=0, resolved_font_tracking=True,
                        outline_width=0, outline_alpha=0,
                        backplate_enabled=False, backplate_alpha=0)
        # One line; landscape face-side placement may wrap a block into two
        # balanced rows and portrait width into up to three
        # (style.script_word_treatments).
        layout = replace(layout, max_lines=3)
    return style, layout


def adapt_template_plans(plans, template, word_prominence=None, *, style=None, layout=None, video_info=None):
    """Seal template emphasis and grammar without changing speech timestamps.

    Redline uses one acoustic beat per phrase; other templates keep their
    existing semantic eligibility and video-wide emphasis budgets.
    """
    if template.rail_grammar:
        if plans and all("rail:resolved" in p.prominence_reasons for p in plans):
            return list(plans)
        if not plans:
            return []
        if style is None or layout is None or video_info is None:
            raise ValueError("Separated group planning requires resolved measurement context")
        from .serif_treatments import compile_serif_treatments
        return compile_serif_treatments(plans, template, style, layout, video_info, word_prominence)
    if template.stack_grammar:
        if plans and all("stack:resolved" in p.prominence_reasons for p in plans):
            return list(plans)
        if not plans:
            return []
        if style is None or layout is None or video_info is None:
            raise ValueError("Stack planning requires resolved style, layout and video dimensions")
        from .stacked_treatments import compile_stacked_treatments
        return compile_stacked_treatments(plans,template,style,layout,video_info)
    if (template.kinetic_grammar or template.stressed_headline_grammar) and plans and all(
            p.design_intensity for p in plans):
        return list(plans)
    if template.handwritten_grammar and plans and all(
            any(reason.startswith("handwritten:") for reason in p.prominence_reasons)
            for p in plans):
        return list(plans)
    if template.balanced_row_width_ratio is not None and plans and all(
            "balanced-rows:resolved" in p.prominence_reasons for p in plans):
        return list(plans)
    if template.anchor_word_grammar:
        if plans and all(any(r.startswith("anchor-word:") for r in p.prominence_reasons) for p in plans):
            return list(plans)
        if style is None or layout is None or video_info is None:
            raise ValueError("Anchor-word planning requires resolved style, layout and video dimensions")
        from .anchor_word_treatments import compile_anchor_word_treatments
        held = hold_until_next(list(plans), template.hold_gap_seconds or 0., video_info.duration)
        return compile_anchor_word_treatments(held, template, style=style, layout=layout,
                                              video_info=video_info)
    if template.isolated_word_grammar:
        if plans and all(any(r.startswith("isolated-word:") for r in p.prominence_reasons) for p in plans):
            return list(plans)
        if style is None or layout is None or video_info is None:
            raise ValueError("Isolated-word planning requires resolved style, layout and video dimensions")
        from .isolated_word_treatments import compile_isolated_word_treatments
        # Time on screen includes the gap-free hold (tscaps runs effects first).
        held = hold_until_next(list(plans), template.hold_gap_seconds or 0., video_info.duration)
        return compile_isolated_word_treatments(held, template, style=style, layout=layout,
                                                video_info=video_info)
    if template.script_word_grammar:
        if plans and all(any(r.startswith("script-word:") for r in p.prominence_reasons) for p in plans):
            return list(plans)
        from .script_word_treatments import compile_script_word_treatments
        held = hold_until_next(list(plans), template.hold_gap_seconds or 0.,
                               video_info.duration if video_info is not None else float("inf"))
        return compile_script_word_treatments(held, template, word_prominence or (), style=style,
                                              layout=layout, video_info=video_info)
    if template.handwritten_grammar:
        from .handwritten_treatments import compile_handwritten_treatments
        return compile_handwritten_treatments(plans, template, word_prominence=word_prominence,
            style=style, layout=layout, video_info=video_info)
    if template.emphasis_threshold is None:
        return list(plans)
    if template.kinetic_grammar or template.stressed_headline_grammar:
        from src._2_speech.prominence import analyze_word_prominence
        from .redline_treatments import apply_redline_phrase_stress, compile_redline_treatments
        if not word_prominence:
            # Direct/offline planning has no audio; use the same explicit phrase
            # fallback as the pipeline instead of a competing lexical selector.
            import numpy as np
            word_prominence = analyze_word_prominence(np.array([], dtype=float), plans, acoustic_primary=True)
        if (len(plans) != len(word_prominence) or any(
                len(p.caption.words) != len(row) for p, row in zip(plans, word_prominence))):
            raise ValueError('Redline stress evidence must match every caption word')
        stressed = apply_redline_phrase_stress(plans, word_prominence)
        if template.stressed_headline_grammar:
            # Redline's landing split runs here, before the headline (which may
            # add a companion word to the primary span) is resolved.
            from .redline_treatments import split_punch_words
            from .stressed_headline_treatments import (compile_stressed_headline_treatments,
                                                       word_stress_scores)
            return compile_stressed_headline_treatments(split_punch_words(stressed), template,
                style=style, layout=layout, video_info=video_info,
                word_stress=word_stress_scores(plans, word_prominence))
        return compile_redline_treatments(stressed,
            template, style=style, layout=layout, video_info=video_info)
    ranked = resolve_phrase_prominence(plans, category=None, word_prominence=word_prominence,
        primary_threshold=template.emphasis_threshold, keyword_threshold=float("inf"))
    budget = floor(len(plans) * template.emphasis_fraction)
    eligible = sorted((i for i, p in enumerate(ranked) if p.primary_span
                       and p.hero_score >= template.emphasis_threshold),
                      key=lambda i: (-ranked[i].hero_score, i))
    selected = {}
    for i in eligible:
        if len(selected) >= budget:
            break
        if any(abs(i-j) <= 1 or
               abs(ranked[i].caption.start-ranked[j].caption.start) < template.emphasis_gap_seconds
               for j in selected):
            continue
        candidates = [k for k in ranked[i].primary_span
                      if clean_token(ranked[i].caption.words[k].text) not in STOPWORDS | V3_HERO_REJECT
                      and clean_token(ranked[i].caption.words[k].text) not in {"right", "clearly", "wow", "usually"}]
        if candidates:
            # Existing acoustic prominence breaks ties within a semantic span.
            scores = word_prominence[i] if word_prominence and i < len(word_prominence) else ()
            selected[i] = max(candidates, key=lambda k: (
                getattr(scores[k], "score", 0.) if k < len(scores) else 0.,
                len(clean_token(ranked[i].caption.words[k].text)), -k))
    adapted = [replace(p, primary_span=(selected[i],) if i in selected else (),
        keyword_spans=(), keyword_indices=(),
        v3_hero_index=selected.get(i), hero_emphasis_index=selected.get(i),
        confident_emphasis_index=selected.get(i), semantic_font_roles=(),
        expression_types=(ExpressionType.NONE,) * len(p.caption.words),
        emphasis_intent=None, treatment_plan=None,
        prominence_reasons=(*p.prominence_reasons,
            "template:accent-selected" if i in selected else "template:quiet-budget"))
        for i, p in enumerate(ranked)]
    if template.hold_gap_seconds is not None:
        adapted = hold_until_next(adapted, template.hold_gap_seconds,
                                  video_info.duration if video_info is not None else float("inf"))
    if template.balanced_row_width_ratio is not None:
        if style is None or layout is None or video_info is None:
            raise ValueError("Balanced row planning requires resolved style, layout and video dimensions")
        from .balanced_row_treatments import compile_balanced_row_treatments
        return compile_balanced_row_treatments(adapted, template, style=style, layout=layout,
                                               video_info=video_info)
    return adapted


def hold_until_next(plans, max_gap, duration):
    """Gap-free display: hold a block to the next onset when the gap is at most
    ``max_gap``, otherwise ``max_gap`` past its last word (capped at the end of
    the video). Word timings are unchanged; blocks never overlap.
    """
    result = []
    for i, plan in enumerate(plans):
        end = plan.caption.end
        following = plans[i + 1].caption.start if i + 1 < len(plans) else None
        if following is not None:
            hold = None if following <= end else following if following - end <= max_gap else end + max_gap
        else:
            hold = min(end + max_gap, duration) if duration > end else None
        result.append(replace(plan, hold_until=hold))
    return result


def resolve_monochrome_polarity(states, plans, style, video, analyses):
    """Choose one monochrome polarity per block from existing measured evidence.

    This is a pre-finalization color adaptation, not a renderer decision. Geometry,
    speech and motion stay unchanged; replay retains the approved state colors.
    """
    from ..palette.palette_registry import PaletteId
    from src._4_layout.contrast_adapter import ContrastSafetyAdapter
    from src._4_layout.text_measurement import measure_rendered_word_bounds

    adapter = ContrastSafetyAdapter(analyses=analyses, video_size=(video.width, video.height))
    result = list(states)
    records = []
    for caption_index, plan in enumerate(plans):
        next_start = plans[caption_index + 1].caption.start if caption_index + 1 < len(plans) else float("inf")
        indices = [i for i,s in enumerate(states) if plan.caption.start <= s.start < next_start]
        bounds = [measure_rendered_word_bounds(s.visual_style or style,w)
                  for i in indices for s in (states[i],) for w in s.rendered_words]
        if not bounds:
            continue
        left,top = min(b[0] for b in bounds),min(b[1] for b in bounds)
        right,bottom = max(b[2] for b in bounds),max(b[3] for b in bounds)
        end = max(states[i].end for i in indices)
        samples = [adapter.measure_background_luminance(
            f.gray_map,(int(left),int(top),int(right-left),int(bottom-top)),
            (f.map_width,f.map_height),(video.width,video.height))[0]
            for f in analyses if plan.caption.start <= f.timestamp <= end and f.gray_map is not None]
        # Require consistently bright sampled surroundings; mixed/dark evidence
        # keeps light text and the existing bounded readability support.
        palette = resolve_palette(PaletteId.MICRO_MONO_DARK if samples and min(samples)>170
                                  else PaletteId.MICRO_MONO)
        for i in indices:
            state = states[i]
            support = replace(state.visual_style or style, font_color=palette.primary,
                              highlight_color=palette.accent)
            result[i] = replace(state,visual_style=support,rendered_words=[
                replace(w,resolved_color=palette.primary) for w in state.rendered_words])
        records.append(dict(start=plan.caption.start,palette=palette.palette_id.value))
    return result,records
