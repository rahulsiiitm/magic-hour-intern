"""Deterministic manual adaptation before measurement and plan finalization."""
from dataclasses import replace
from math import ceil

from magic_hour_subtitles.core.models import ExpressionType
from ..planning.caption_analysis import select_phrase_keywords
from ..semantics.phrase_prominence import resolve_phrase_prominence
from ..palette.palette_registry import resolve_palette


MANUAL_TEMPLATE_HORIZONTAL_INSET_RATIO = .08
STRETCHED_ONSET_BASE_SECONDS = .18
STRETCHED_ONSET_LETTER_SECONDS = .07


def _clean_sealed_type(style, **extra):
    """Style for a text grammar that seals each word's face, size and role.

    The generic dynamic renderer must not add its own emphasis on top: no
    active/accent scaling or roles, no opening fade, no outline, optical core
    glow or backing box, and reveals land on the speech onset (visual only;
    canonical word times are untouched). ``extra`` adds the grammar's own
    readability choices.
    """
    return replace(style, normal_scale=1., active_scale_delta=0., creative_accent_roles=(),
                   opening_fade_duration_ms=0, accent_active_only=False,
                   optical_core_glow_enabled=False, perceptual_word_offset_ms=0,
                   outline_width=0, outline_alpha=0, backplate_enabled=False, backplate_alpha=0,
                   **extra)


def apply_template_execution_settings(style, layout, template, video_info=None, *, platform=None):
    """Resolve reusable palette/layout controls, never source-derived styling.

    ``platform`` names a vertical-feed safe area (tiktok/reels/shorts); None
    satisfies all of them. Reading-line and face-side templates consume it.
    """
    if template.listed and video_info is not None:
        # Resolve the usable canvas before chunk fitting, row measurement and
        # placement. Final Layer 4 approval budgets visible ink/support inside
        # this same inset. Stronger portrait/platform/user margins still win.
        layout = replace(layout, margin_x=max(layout.margin_x,
            ceil(video_info.width * MANUAL_TEMPLATE_HORIZONTAL_INSET_RATIO)))
    if (template.reading_line_placement or template.face_side_placement) and video_info is not None:
        from .platform_presets import resolve_platform_safe_area
        area = resolve_platform_safe_area(platform, video_info.width, video_info.height)
        # Centered text needs symmetric clearance from the wider side inset
        # (the action rail), so wrapping and fitting see the true canvas.
        rail = ceil(video_info.width * max(area.left, area.right))
        layout = replace(layout, margin_x=rail if template.portrait_full_safe_width
                         and video_info.height > video_info.width else max(layout.margin_x, rail))
    style = replace(style, text_blend_mode=template.text_blend_mode)
    if template.palette_id is not None:
        palette = resolve_palette(template.palette_id)
        style = replace(style, font_color=palette.primary, highlight_color=palette.accent,
                        white_glow_color=palette.glow_rgb)
    if template.max_lines is not None:
        layout = replace(layout, max_lines=min(layout.max_lines, template.max_lines))
    if template.kinetic_grammar:
        # The soft shadow alone separates text from the frame. Edge punctuation
        # keeps its word's color ("COMMON." red, period included).
        style = _clean_sealed_type(style, black_glow_enabled=False)
    if template.stressed_headline_grammar:
        # Soft shadow only; colors and roles are sealed per word, so
        # punctuation keeps its word's color.
        style = _clean_sealed_type(style, black_glow_enabled=False, white_glow_enabled=False,
                                   numeric_font_path=style.font_path)
    if template.kinetic_grammar or template.stressed_headline_grammar:
        # The grammar may have support/hero/support rows even when the caller
        # supplied the ordinary two-line default. All rows remain measured.
        layout = replace(layout, max_lines=3)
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
        style = _clean_sealed_type(style, numeric_font_path=style.font_path,
                                   resolved_font_tracking=True)
        # The reference row limit holds in portrait as well; landscape may
        # take its own, lower limit.
        rows = template.max_lines or layout.max_lines
        if (template.landscape_max_lines is not None and video_info is not None
                and video_info.width > video_info.height):
            rows = template.landscape_max_lines
        layout = replace(layout, max_lines=rows)
    if template.isolated_word_grammar:
        # The drop shadow over the wide black haze (preset) is the only support.
        style = _clean_sealed_type(style, numeric_font_path=style.font_path,
                                   white_glow_enabled=False)
        layout = replace(layout, max_lines=template.max_lines or layout.max_lines)
        if video_info is not None:
            # Left-aligned at 6% of the width: only the platform's left inset
            # bounds the left edge (the symmetric centered-text margin would push
            # the block right). The right inset is kept by row wrapping and the
            # reading-line planner instead.
            from .platform_presets import resolve_platform_safe_area
            area = resolve_platform_safe_area(platform, video_info.width, video_info.height)
            layout = replace(layout, margin_x=ceil(video_info.width * area.left))
    if template.hush_grammar:
        # The preset's white bloom is the only support (no dark haze; the
        # bright-backdrop shadow adds one on bright frames); one left-aligned
        # line, two rows only for a group over the character limit. The
        # visual style plan re-enables the optical core glow for any style
        # without a stroke, so its strength is zeroed: the reference has no
        # dark edge at all.
        style = _clean_sealed_type(style, numeric_font_path=style.font_path,
                                   resolved_font_tracking=True, black_glow_enabled=False,
                                   optical_core_glow_alpha=0)
        layout = replace(layout, max_lines=2)
    if template.script_word_grammar:
        # The preset's black glow is the only support.
        style = _clean_sealed_type(style, numeric_font_path=style.font_path,
                                   resolved_font_tracking=True)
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
    if (template.kinetic_grammar or template.stressed_headline_grammar) and plans and all(
            p.design_intensity for p in plans):
        return list(plans)
    if template.balanced_row_width_ratio is not None and plans and all(
            "balanced-rows:resolved" in p.prominence_reasons for p in plans):
        return list(plans)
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
    if template.hush_grammar:
        if plans and all(any(r.startswith("hush:") for r in p.prominence_reasons) for p in plans):
            return list(plans)
        from .hush_treatments import compile_hush_treatments
        held = hold_until_next(list(plans), template.hold_gap_seconds or 0.,
                               video_info.duration if video_info is not None else float("inf"))
        return compile_hush_treatments(held, template, word_prominence or ())
    if template.emphasis_threshold is None:
        return list(plans)
    if template.acoustic_phrase_stress:
        from magic_hour_subtitles._2_speech.prominence import analyze_word_prominence
        from ..semantics.acoustic_phrase_stress import apply_acoustic_phrase_stress, split_punch_words
        if not word_prominence:
            # Direct/offline planning has no audio; use the same explicit phrase
            # fallback as the pipeline instead of a competing lexical selector.
            import numpy as np
            word_prominence = analyze_word_prominence(np.array([], dtype=float), plans, acoustic_primary=True)
        if (len(plans) != len(word_prominence) or any(
                len(p.caption.words) != len(row) for p, row in zip(plans, word_prominence))):
            raise ValueError('Acoustic stress evidence must match every caption word')
        stressed = apply_acoustic_phrase_stress(plans, word_prominence)
        if template.stressed_headline_grammar:
            # The landing split runs here, before the headline (which may add a
            # companion word to the primary span) is resolved.
            from .stressed_headline_treatments import (compile_stressed_headline_treatments,
                                                       word_stress_scores)
            return compile_stressed_headline_treatments(split_punch_words(stressed), template,
                style=style, layout=layout, video_info=video_info,
                word_stress=word_stress_scores(plans, word_prominence))
        if template.kinetic_grammar:
            from .redline_treatments import compile_redline_treatments
            return compile_redline_treatments(stressed,
                template, style=style, layout=layout, video_info=video_info)
        return stressed
    ranked = resolve_phrase_prominence(plans, category=None, word_prominence=word_prominence,
        primary_threshold=template.emphasis_threshold, keyword_threshold=float("inf"))
    selected = select_phrase_keywords([p.caption for p in ranked])
    adapted = [replace(p, primary_span=(selected[i],) if i in selected else (),
        keyword_spans=(), keyword_indices=(),
        dynamic_hero_index=selected.get(i), hero_emphasis_index=selected.get(i),
        confident_emphasis_index=selected.get(i), semantic_font_roles=(),
        expression_types=(ExpressionType.NONE,) * len(p.caption.words),
        emphasis_intent=None, treatment_plan=None,
        prominence_reasons=(*p.prominence_reasons,
            "template:accent-selected" if i in selected else "template:quiet-cadence"))
        for i, p in enumerate(ranked)]
    if template.trim_stretched_onsets:
        adapted = trim_stretched_onsets(adapted)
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


def trim_stretched_onsets(plans):
    """One-word blocks: a word aligned to more than twice the time its letters
    plausibly take (over music the aligner can absorb the pause before it)
    starts that plausible time before its end. Ends are unchanged.
    """
    result = []
    for plan in plans:
        if len(plan.caption.words) == 1:
            word = plan.caption.words[0]
            plausible = STRETCHED_ONSET_BASE_SECONDS + STRETCHED_ONSET_LETTER_SECONDS * sum(
                c.isalnum() for c in word.text)
            if word.end - word.start > 2 * plausible:
                plan = replace(plan, caption=replace(plan.caption, words=[replace(word, start=word.end - plausible)]))
        result.append(plan)
    return result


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


def narrower_compositions(plans, template, *, style, layout, video_info):
    """The grammar's narrower re-wraps of ``plans`` (same type sizes), widest first.

    Focus placement tries them, per shot, when the authored wrap cannot sit
    clear of the subject. Landscape only, as the face-side wraps: a portrait
    frame is too narrow and they stack one word per line. Grammars without
    re-wraps return none.
    """
    if video_info.width <= video_info.height:
        return []
    if template.isolated_word_grammar:
        from .isolated_word_treatments import LANDSCAPE_FACE_SIDE_WRAPS, compile_isolated_word_treatments
        return [compile_isolated_word_treatments(plans, template, style=style, layout=layout,
                                                 video_info=video_info, wrap_ratio=wrap)
                for wrap in LANDSCAPE_FACE_SIDE_WRAPS if wrap is not None]
    return []


def landscape_face_side_planner(template):
    """The grammar's whole-composition face-side planner (landscape only).

    Every ``landscape_face_side`` template places each shot epoch beside the
    speaker through one of these, with the same call contract; the pipeline
    then applies the shared readable-type floor.
    """
    if template.isolated_word_grammar:
        from .isolated_word_treatments import plan_isolated_word_face_side
        return plan_isolated_word_face_side
    if template.stressed_headline_grammar:
        from .stressed_headline_treatments import plan_stressed_headline_face_side
        return plan_stressed_headline_face_side
    if template.script_word_grammar:
        from .script_word_treatments import plan_script_word_face_side
        return plan_script_word_face_side
    if template.hush_grammar:
        from .hush_treatments import plan_hush_face_side
        return plan_hush_face_side
    raise ValueError(f"{template.template_id} has no landscape face-side planner")
