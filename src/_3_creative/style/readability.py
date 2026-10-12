"""Bounded Layer 3 readability support from final-region sampled evidence.

Runs after creative and subject-palette styling. It resolves a solid per-word
fill when Difference lacks contrast, or existing dark stroke/permitted backing.
Speech timing and motion remain unchanged.
"""
from dataclasses import replace
from math import ceil, floor

import numpy as np

from src.core.models import FontRole, StyleConfig, SubtitleState, VideoInfo, FrameAnalysis
from .visual_style_plan import ContrastPolicy

# Tiny highlights do not justify a caption-wide treatment. Broad failures do.
MIN_POOR_CONTRAST_FRACTION = 0.20
MAX_EVIDENCE_DISTANCE_SECONDS = 0.5
MAX_SUPPORT_EDGE_WIDTH = 2
MAX_SUPPORT_EDGE_ALPHA = 220
MAX_SUPPORT_BACKING_ALPHA = 205
# Block-consistent support: a caption block keeps backing only when backed
# states cover this share of its display time; then every state of the block
# uses the same (strongest) backing, so it never flickers mid-caption.
MIN_BLOCK_SUPPORT_FRACTION = 0.30


def _relative_luma(values):
    channel = np.asarray(values, dtype=float) / 255
    return np.where(channel <= .04045, channel / 12.92, ((channel + .055) / 1.055) ** 2.4)


def _color_luma(color):
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return float(np.dot(_relative_luma(rgb), (.2126, .7152, .0722)))


def _local_pixels(frame, box, video):
    height,width=frame.gray_map.shape[:2]
    left,top,right,bottom=box
    x0,y0=max(0,floor(left*width/video.width)),max(0,floor(top*height/video.height))
    x1,y1=min(width,ceil(right*width/video.width)),min(height,ceil(bottom*height/video.height))
    return frame.gray_map[y0:y1,x0:x1].astype(float).ravel()


def resolve_difference_word_fills(states, base, video, analyses, regions, policy):
    """Keep Difference unless its glyph background lacks contrast; seal one fill per word.

    Existing sampled luma is a contrast proxy. The decision covers the word's
    whole display, so an entrance or source change cannot flicker its polarity.
    """
    frames=[f for f in analyses if isinstance(f.gray_map,np.ndarray) and f.gray_map.size]
    cuts=sorted(f.timestamp for f in frames if f.scene_cut)
    samples,needs_fill={},set()
    def key(word):
        return (word.text,word.raw_start,word.raw_end,word.resolved_font_path)
    for state,boxes in zip(states,regions,strict=True):
        style=state.visual_style or base
        first=min(frames,key=lambda f:abs(f.timestamp-state.start)) if frames else None
        if first is None or abs(first.timestamp-state.start)>MAX_EVIDENCE_DISTANCE_SECONDS or any(
                min(first.timestamp,state.start)<cut<=max(first.timestamp,state.start) for cut in cuts):
            continue
        visible=[first]+[f for f in frames if state.start<f.timestamp<state.end]
        for word,box in zip(state.rendered_words,boxes,strict=True):
            if (word.resolved_blend_mode or style.text_blend_mode)!='difference' or not word.text:
                continue
            pixels=np.concatenate([_local_pixels(f,box,video) for f in visible])
            if not pixels.size:
                continue
            identity=key(word)
            samples.setdefault(identity,[]).append(pixels)
            color=word.resolved_color or style.font_color
            rgb=np.array([int(color[i:i+2],16) for i in (1,3,5)])
            foreground=_relative_luma(np.abs(pixels[:,None]-rgb))@np.array((.2126,.7152,.0722))
            background=_relative_luma(pixels)
            ratios=(np.maximum(foreground,background)+.05)/(np.minimum(foreground,background)+.05)
            if float(np.mean(ratios<policy.target_contrast_ratio))>=MIN_POOR_CONTRAST_FRACTION:
                needs_fill.add(identity)
    choices,records={},[]
    for identity in needs_fill:
        background=_relative_luma(np.concatenate(samples[identity]))
        black=(background+.05)/.05
        white=1.05/(background+.05)
        fill='#000000' if np.percentile(black,10)>=np.percentile(white,10) else '#FFFFFF'
        choices[identity]=fill
        records.append(dict(word=identity[0],start=identity[1],fill=fill,reason='low_difference_contrast'))
    result=[replace(state,rendered_words=[replace(w,resolved_blend_mode='normal',resolved_color=choices[key(w)])
            if key(w) in choices else w for w in state.rendered_words]) for state in states]
    return result,sorted(records,key=lambda r:(r['start'] or 0.,r['word']))


def _measure_local_evidence(state, style, video, boxes, frame, policy):
    samples, contrasts, colors = [], [], []
    for word, (left, top, right, bottom) in zip(state.rendered_words, boxes, strict=True):
        if not word.text or word.opacity <= 0 or word.visible_characters == 0:
            continue
        pixels = _local_pixels(frame,(left,top,right,bottom),video)
        if not pixels.size:
            continue
        color = word.resolved_color or (style.highlight_color if word.font_role in (FontRole.HIGHLIGHT, FontRole.NUMERIC) else style.font_color)
        foreground = _color_luma(color)
        # Existing dark backing already supplies separation; do not stack support.
        if style.backplate_enabled:
            pixels = pixels * (1 - style.backplate_alpha / 255) + int(style.backplate_color[1:3], 16) * style.backplate_alpha / 255
        if (word.resolved_blend_mode or style.text_blend_mode) == "difference":
            rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)])
            # Existing gray-map evidence is a luminance proxy, not RGB inference.
            foreground = _relative_luma(np.abs(pixels[:, None] - rgb)) @ np.array((.2126, .7152, .0722))
        background = _relative_luma(pixels)
        ratio = (np.maximum(foreground, background) + .05) / (np.minimum(foreground, background) + .05)
        samples.extend(pixels); contrasts.extend(ratio); colors.append(color)
    if not samples:
        return None
    target = _contrast_target(state, style, policy)
    poor_fraction = float(np.mean(np.asarray(contrasts) < target))
    p10 = float(np.percentile(contrasts, 10))
    return samples, colors, {"sample_timestamp": frame.timestamp,
        "local_luma_mean": round(float(np.mean(samples)), 3),
        "local_luma_p90": round(float(np.percentile(samples, 90)), 3),
        "contrast_p10": round(p10, 3),
        "poor_contrast_fraction": round(poor_fraction, 3),
        "foreground_colors": sorted(set(colors))}


def _contrast_target(state, style, policy):
    # The large-display policy is authored only for Redline's real ExtraBold
    # face. Small support retains the ordinary contrast target; no other
    # template changes its readability policy.
    if policy.mode == 'large_display' and any(style.font_size*w.scale < 24
            for w in state.rendered_words if w.text):
        return 4.5
    return policy.target_contrast_ratio


def apply_local_readability_support(
    states: list[SubtitleState], base: StyleConfig, video: VideoInfo,
    analyses: list[FrameAnalysis], regions: list[list[tuple[int, int, int, int]]],
    policy: ContrastPolicy,
) -> tuple[list[SubtitleState], list[dict]]:
    """Resolve support using local gray-map pixels under final visible words.

    Missing/distant evidence leaves styling unchanged. Existing scene-cut
    evidence prevents borrowing a sample from the other side of a known cut.
    Grayscale evidence yields a WCAG-informed luminance proxy, not RGB WCAG.
    """
    frames = [f for f in analyses if isinstance(f.gray_map, np.ndarray) and f.gray_map.size]
    cuts = sorted(f.timestamp for f in analyses if f.scene_cut)
    result, records = [], []
    for index, (state, boxes) in enumerate(zip(states, regions, strict=True)):
        style = state.visual_style or base
        record = {"state_index": index, "start": state.start, "end": state.end,
                  "regions": boxes, "treatment": "unchanged"}
        frame = min(frames, key=lambda f: abs(f.timestamp - state.start)) if frames else None
        if frame is None or abs(frame.timestamp - state.start) > MAX_EVIDENCE_DISTANCE_SECONDS or any(
            min(frame.timestamp, state.start) < cut <= max(frame.timestamp, state.start) for cut in cuts
        ):
            record["reason"] = "local_evidence_unavailable"
            result.append(state); records.append(record)
            continue
        # A held state can see moving imagery or a cut while its anchor stays
        # fixed. Cover its entire display interval using existing samples.
        candidates = [frame] + [f for f in frames if state.start < f.timestamp < state.end]
        measured = [e for f in candidates
                    if (e := _measure_local_evidence(state, style, video, boxes, f, policy)) is not None]
        if not measured:
            record["reason"] = "empty_visible_region"
            result.append(state); records.append(record)
            continue
        bright = [e for e in measured if e[2]["local_luma_p90"] >= 135]
        samples, colors, evidence = max(measured if style.text_blend_mode == "difference" else (bright or measured), key=lambda e: e[2]["poor_contrast_fraction"])
        record.update(evidence)
        poor_fraction = evidence["poor_contrast_fraction"]
        p10 = evidence["contrast_p10"]
        existing_dark_edge = (style.outline_width >= 1 and style.outline_alpha >= 200
                              and _color_luma(style.outline_color) < .05
                              and all(not w.resolved_weight_boost or w.resolved_edge_alpha is not None
                                      for w in state.rendered_words))
        if style.text_blend_mode == "normal" and record["local_luma_p90"] < 135:
            record["reason"] = "outside_bright_background_scope"
            result.append(state); records.append(record)
            continue
        if poor_fraction < MIN_POOR_CONTRAST_FRACTION or existing_dark_edge:
            record["reason"] = "adequate_contrast" if not existing_dark_edge else "existing_dark_edge"
            result.append(state); records.append(record)
            continue
        if (policy.allow_shadow_strengthening and style.white_glow_enabled
                and style.black_glow_enabled and style.black_glow_color == (255,255,255)):
            # A wide white bloom hides a fine edge on cardboard/cream. Keep
            # both authored glow layers and separate them with a dark shade.
            supported = replace(style,shadow_color='#000000',shadow_alpha=max(220,style.shadow_alpha),
                                shadow_blur=max(style.shadow_blur,.16*style.font_size),
                                shadow_offset=max(style.shadow_offset,round(.05*style.font_size)),
                                shadow_under_glow=True,outline_color='#000000',
                                outline_width=max(1,style.outline_width),outline_alpha=220)
            result.append(replace(state,visual_style=supported,rendered_words=[
                replace(w,resolved_edge_alpha=220) for w in state.rendered_words]))
            record.update(treatment='dark_shadow',reason='white_bloom_on_bright_background',
                          shadow_alpha=supported.shadow_alpha,shadow_blur=supported.shadow_blur)
            records.append(record)
            continue
        if not policy.allow_edge_strengthening:
            if policy.allow_backing:
                # Use the existing backing primitive when the authored visual
                # identity forbids an edge. Final geometry approval budgets its
                # padding; replay persists this resolved support unchanged.
                background = float(np.percentile(samples, 90))
                foreground = min(_color_luma(color) for color in colors)
                alpha = next((a for a in range(1, MAX_SUPPORT_BACKING_ALPHA + 1)
                    if (foreground + .05) / (float(_relative_luma(background*(1-a/255))) + .05)
                    >= _contrast_target(state, style, policy)), MAX_SUPPORT_BACKING_ALPHA)
                supported = replace(style,backplate_enabled=True,
                                    backplate_alpha=max(style.backplate_alpha,alpha))
                if policy.mode == 'large_display':
                    supported = replace(supported, backplate_padding_ratio=.035,
                                        backplate_radius_ratio=.04)
                result.append(replace(state,visual_style=supported))
                record.update(treatment="backing",reason="edge_disallowed_local_low_contrast",
                              backplate_alpha=supported.backplate_alpha)
                records.append(record)
                continue
            record["reason"] = "edge_support_disallowed"
            result.append(state); records.append(record)
            continue
        # Smallest opacity meeting the permitted contrast target against local
        # bright evidence. Bound both opacity and width; never change the hue.
        background = float(np.percentile(samples, 90))
        foreground = (min(float(_relative_luma(np.abs(background - np.array([int(color[i:i + 2], 16)
                         for i in (1, 3, 5)]))) @ np.array((.2126, .7152, .0722))) for color in colors)
                      if style.text_blend_mode == "difference"
                      else min(_color_luma(color) for color in colors))
        alpha = next((a for a in range(1, MAX_SUPPORT_EDGE_ALPHA + 1)
                      if (foreground + .05) / (float(_relative_luma(background * (1 - a / 255))) + .05)
                      >= policy.target_contrast_ratio), MAX_SUPPORT_EDGE_ALPHA)
        width = 2 if poor_fraction >= .75 and p10 < 1.5 else 1
        supported = replace(style, outline_color="#000000", outline_width=max(style.outline_width, min(width, MAX_SUPPORT_EDGE_WIDTH)),
                            outline_alpha=min(MAX_SUPPORT_EDGE_ALPHA, max(style.outline_alpha if style.outline_width > 0 else 0, alpha)))
        result.append(replace(state, visual_style=supported, rendered_words=[
            replace(word, resolved_edge_alpha=supported.outline_alpha) for word in state.rendered_words
        ]))
        record.update(treatment="dark_edge", outline_width=supported.outline_width,
                      outline_alpha=supported.outline_alpha, reason="local_low_contrast")
        records.append(record)
    return result, records


def unify_block_readability_support(states, base, blocks):
    """Resolve one support treatment per caption block (backing and shadow).

    Contrast tiers and local readability decide support per reveal state;
    within one caption that would make a backing box or a heavier shadow
    switch on and off as words appear. blocks lists the state indices of
    each caption block. A block keeps backing only when backed states cover
    MIN_BLOCK_SUPPORT_FRACTION of its display time (then all states share the
    strongest backing); otherwise no state in it is backed. Shadow uses the
    block's strongest resolved shadow. Speech, geometry, glyph colors and the
    authored edge are untouched.
    """
    result, records = list(states), []
    for block in blocks:
        if not block:
            continue
        styles = [states[i].visual_style or base for i in block]
        durations = [max(0., states[i].end - states[i].start) for i in block]
        backed = [s for s in styles if s.backplate_enabled]
        share = (sum(d for d, s in zip(durations, styles) if s.backplate_enabled)
                 / max(sum(durations), 1e-9))
        keep = bool(backed) and share >= MIN_BLOCK_SUPPORT_FRACTION
        strongest = max(backed, key=lambda s: s.backplate_alpha) if keep else None
        shadow = max(styles, key=lambda s: (s.shadow_alpha, s.shadow_blur, s.shadow_offset))
        for i, style in zip(block, styles):
            unified = replace(style, backplate_enabled=keep,
                              shadow_alpha=shadow.shadow_alpha, shadow_blur=shadow.shadow_blur,
                              shadow_offset=shadow.shadow_offset)
            source = strongest if keep else base
            unified = replace(unified, backplate_alpha=source.backplate_alpha,
                              backplate_color=source.backplate_color,
                              backplate_padding_ratio=source.backplate_padding_ratio,
                              backplate_radius_ratio=source.backplate_radius_ratio)
            result[i] = replace(states[i], visual_style=None if unified == base else unified)
        records.append(dict(start=round(states[block[0]].start, 3), states=len(block),
                            backing=keep, backing_share=round(share, 3),
                            backplate_alpha=strongest.backplate_alpha if keep else 0,
                            shadow_alpha=shadow.shadow_alpha))
    return result, records
