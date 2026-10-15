"""Layout engine for subtitle text wrapping and positioning.

Uses Pillow font metrics to measure word widths, then groups words into
lines, lines into pages, and pages into timed SubtitleState snapshots
for all three display modes (karaoke, word, chunk).
"""

from __future__ import annotations

from dataclasses import replace
from math import ceil, floor

from PIL import ImageFont

from .caption_composition import (
    CaptionComposition,
    CaptionCompositionPolicy,
    CompositionDiagnostics,
)
from .._3_creative.typography.display_text import DisplayToken, format_display_tokens
from magic_hour_subtitles._2_speech.chunking_rules import AVOID_END_WORDS
from magic_hour_subtitles.core.models import (
    CaptionPlan,
    CaptionStyle,
    ExpressionType,
    FontRole,
    LayoutConfig,
    Line,
    Page,
    Placement,
    PlacementPlan,
    RenderedWord,
    SemanticFontRole,
    StyleConfig,
    SubtitleState,
    Tone,
    VideoInfo,
    Word,
    WordTimingDiagnostic,
)
from .._3_creative.style.style_resolver import resolve_style_behavior
from .._3_creative.style.styles import (
    DYNAMIC_STYLE_DEFAULTS,
    POLISHED_STYLE_DEFAULTS,
    get_word_font_role,
    resolve_style_config,
    resolve_style_fonts,
)
from .._3_creative.typography.typography import measure_word, shadow_padding
from .._3_creative.motion.motion_style_plan import css_ease
from magic_hour_subtitles.core.models import ResolvedCaptionLine, ResolvedWordStyle, ResolvedDecorationLine
from .constraints import AvoidanceSeverity, AvoidanceZone, LayoutConstraints
from .geometry import (
    BOTTOM_CENTER_SAFE,
    BOTTOM_CENTER_SAFE_ANCHOR_Y,
    CENTER_MIDDLE,
    LEFT_MIDDLE,
    POSITION_ANCHORS,
    RIGHT_MIDDLE,
    Rect,
    Point,
    is_forbidden_anchor,
    rects_approx_equal,
    resolve_anchor_y,
    within_tolerance,
)

MIN_DYNAMIC_STATE_DURATION = 0.10
PORTRAIT_FONT_SIZE_RATIO = 0.039
PORTRAIT_MARGIN_X_RATIO = 0.15
PORTRAIT_MARGIN_Y_RATIO = 0.06
PORTRAIT_MAX_LINES = 2
PORTRAIT_KEYWORD_SCALE_MAX = 1.08
PORTRAIT_ACTIVE_SCALE_MAX = 1.10
PORTRAIT_COMBINED_SCALE_MAX = 1.15


def is_portrait(video: VideoInfo) -> bool:
    return video.height > video.width


def resolve_visual_config(
    video: VideoInfo,
    style: StyleConfig,
    layout: LayoutConfig,
) -> tuple[StyleConfig, LayoutConfig]:
    """Resolve style values and conservative portrait-only layout limits."""
    behavior = resolve_style_behavior(style)
    style = resolve_style_config(video, style)
    if behavior.max_layout_lines is not None:
        layout = replace(
            layout,
            max_lines=min(behavior.max_layout_lines, max(1, layout.max_lines)),
        )
    if is_forbidden_anchor(layout.position):
        layout = replace(
            layout,
            position=BOTTOM_CENTER_SAFE,
            fallback_reason=f"forbidden_anchor_{layout.position.strip().lower()}",
        )

    if not is_portrait(video):
        return style, layout

    font_cap = (
        style.font_size
        if behavior.progressive_reveal
        else max(1, int(round(video.height * PORTRAIT_FONT_SIZE_RATIO)))
    )
    resolved_font_size = min(max(1, style.font_size), font_cap)
    resolved_highlight_size = style.highlight_size
    if resolved_highlight_size > 0:
        resolved_highlight_size = min(
            resolved_highlight_size,
            max(resolved_font_size, int(round(font_cap * 1.15))),
        )
    proportional_outline = max(
        2,
        min(5, int(round(resolved_font_size * 0.09))),
    )
    proportional_shadow = max(
        1,
        min(2, int(round(resolved_font_size * 0.045))),
    )
    resolved_style = replace(
        style,
        font_size=resolved_font_size,
        highlight_size=resolved_highlight_size,
        outline_width=min(style.outline_width, proportional_outline),
        shadow_offset=min(style.shadow_offset, proportional_shadow),
    )
    resolved_layout = replace(
        layout,
        max_lines=min(max(1, layout.max_lines), PORTRAIT_MAX_LINES),
        margin_x=max(layout.margin_x, int(round(video.width * PORTRAIT_MARGIN_X_RATIO))),
        margin_y=max(layout.margin_y, int(round(video.height * PORTRAIT_MARGIN_Y_RATIO))),
    )
    return resolved_style, resolved_layout


def resolve_caption_style(
    video: VideoInfo,
    style: CaptionStyle,
) -> CaptionStyle:
    """Cap animated emphasis only for portrait output."""
    if not is_portrait(video):
        return style
    return replace(
        style,
        keyword_scale=min(style.keyword_scale, PORTRAIT_KEYWORD_SCALE_MAX),
        active_scale=min(style.active_scale, PORTRAIT_ACTIVE_SCALE_MAX),
        combined_scale=min(style.combined_scale, PORTRAIT_COMBINED_SCALE_MAX),
    )


def resolve_word_scale(
    style: CaptionStyle,
    tone: Tone,
    expression: ExpressionType,
    *,
    is_active: bool,
    legacy_keyword: bool = False,
) -> float:
    """Resolve one bounded scale instead of multiplying emphasis effects."""
    expr_val = getattr(expression, "value", expression)
    if expr_val == ExpressionType.NONE.value or expression == ExpressionType.NONE:
        if legacy_keyword and is_active:
            return style.combined_scale
        if legacy_keyword:
            return style.keyword_scale
        return style.active_scale if is_active else 1.0

    targets = {
        ExpressionType.CONTENT_KEYWORD: (1.06, 1.10),
        ExpressionType.NUMERIC_MAGNITUDE: (1.07, 1.09),
        ExpressionType.CONTRAST_REVEAL: (1.04, 1.07),
        ExpressionType.QUESTION_CUE: (1.08, 1.10),
    }
    if expr_val == ExpressionType.TONE_TRIGGER.value or expression == ExpressionType.TONE_TRIGGER:
        tone_val = getattr(tone, "value", tone)
        target = {
            Tone.EXCITED.value: (1.10, 1.12),
            Tone.SERIOUS.value: (1.07, 1.09),
            Tone.QUESTION.value: (1.08, 1.10),
            Tone.NEUTRAL.value: (1.08, 1.10),
        }.get(tone_val, (1.08, 1.10))[int(is_active)]
    else:
        for k, v in targets.items():
            if expression == k or expr_val == k.value:
                target = v[int(is_active)]
                break
        else:
            target = 1.0
    return max(1.0, min(target, style.combined_scale))


class LayoutEngine:
    """Calculates text wrapping and produces positioned SubtitleStates."""

    def __init__(
        self,
        video: VideoInfo,
        style: StyleConfig,
        layout: LayoutConfig,
        composition_policy: CaptionCompositionPolicy | None = None,
        resolved_lines: tuple[ResolvedCaptionLine, ...] = (),
        constraints: LayoutConstraints | None = None,
        resolved_word_styles: tuple[ResolvedWordStyle, ...] = (),
    ) -> None:
        style = resolve_style_fonts(style)
        self.video = video
        self.style = style
        self.style_behavior = resolve_style_behavior(style)
        self.layout = layout
        self.composition_policy = composition_policy
        self.resolved_lines = tuple(resolved_lines)
        self.resolved_word_styles = tuple(resolved_word_styles)
        self.composition_diagnostics: dict[int, CompositionDiagnostics] = {}
        self.timing_diagnostics: list[WordTimingDiagnostic] = []
        self._caption_engines: dict[tuple, LayoutEngine] = {}

        self.font = ImageFont.truetype(style.font_path, style.font_size)
        highlight_size = (
            style.highlight_size if style.highlight_size > 0 else style.font_size
        )
        self.highlight_font = ImageFont.truetype(style.font_path, highlight_size)
        self._dynamic_fonts: dict[int, ImageFont.FreeTypeFont] = {}
        if style.editorial_font_path:
            try:
                self.editorial_font = ImageFont.truetype(
                    style.editorial_font_path,
                    style.font_size,
                )
            except Exception:
                if style.font_pair is not None:
                    raise
                self.editorial_font = self.font
        else:
            self.editorial_font = self.font
        self._dynamic_editorial_fonts: dict[int, ImageFont.FreeTypeFont] = {}
        if getattr(style, "numeric_font_path", ""):
            try:
                self.numeric_font = ImageFont.truetype(
                    style.numeric_font_path,
                    style.font_size,
                )
            except Exception:
                self.numeric_font = self.font
        else:
            self.numeric_font = self.font
        self._dynamic_numeric_fonts: dict[int, ImageFont.FreeTypeFont] = {}
        self.space_width = self.font.getlength(" ")
        if self.style_behavior.is_polished:
            self.space_width = self._dynamic_font(style.normal_scale).getlength(" ") * POLISHED_STYLE_DEFAULTS.word_spacing

        if self.style_behavior.is_dynamic:
            self.space_width = measure_word(style, " ", FontRole.PRIMARY, style.normal_scale).advance * DYNAMIC_STYLE_DEFAULTS.word_spacing

        if composition_policy is not None:
            self.space_width *= composition_policy.word_spacing_multiplier

        # Subtitle area
        self.area_width = video.width - 2 * layout.margin_x
        if self.style_behavior.is_dynamic and video.width > video.height:
            # Compact blocks can fit beside a speaker; full-width phrases
            # leave the placement policy no clear space to choose.
            self.area_width = min(self.area_width, round(video.width * (
                composition_policy.caption_width_ratio if composition_policy is not None
                and composition_policy.caption_width_ratio is not None
                else DYNAMIC_STYLE_DEFAULTS.landscape_caption_width_ratio)))
        self.area_x_start = layout.margin_x
        if self.style_behavior.is_dynamic:
            self.area_x_start = (video.width - self.area_width) // 2

        # Vertical anchor with explicit fallback reason for forbidden anchors
        anchor_frac, fallback_reason = resolve_anchor_y(layout.position)
        self.anchor_y = int(video.height * anchor_frac)
        self.layout_fallback_reason = layout.fallback_reason or fallback_reason

        # Configure neutral LayoutConstraints
        if constraints is not None:
            self.constraints = constraints
        else:
            m_x = float(layout.margin_x)
            margin_x_frac = m_x / max(1.0, float(video.width)) if m_x >= 1.0 else m_x
            self.constraints = LayoutConstraints.from_dimensions(
                video_width=video.width,
                video_height=video.height,
                margin_x=margin_x_frac,
                min_scale=getattr(layout, "min_scale", 0.8),
                max_scale=getattr(layout, "max_scale", 1.3),
                max_lines=getattr(layout, "max_lines", 2),
                line_gap_multiplier=getattr(composition_policy, "line_gap_multiplier", 1.0) if composition_policy else 1.0,
            )

    def evaluate_ordered_candidates(
        self,
        candidate_anchors: Sequence[str],
        measured_boxes: dict[str, Rect],
    ) -> tuple[str, str | None]:
        """Evaluate Layer 3 ordered candidates against constraints.
        
        Never invents new candidates. Evaluates candidates strictly in the order provided.
        """
        if not candidate_anchors:
            return BOTTOM_CENTER_SAFE, None

        best_anchor = None
        best_penalty = float("inf")

        for anchor in candidate_anchors:
            # Check if anchor is forbidden in production
            if is_forbidden_anchor(anchor):
                continue
            box = measured_boxes.get(anchor)
            if box is None:
                # If no measured box provided, accept candidate in preference order
                return anchor, None
            is_valid, penalty, _ = self.constraints.evaluate_box(box)
            if is_valid and penalty < best_penalty:
                best_penalty = penalty
                best_anchor = anchor
                if penalty == 0.0:
                    # Perfect fit with zero soft penalty
                    break

        if best_anchor is not None:
            return best_anchor, None

        # All candidates failed constraints -> fall back to safe anchor with explicit reason
        return BOTTOM_CENTER_SAFE, "all_candidates_failed_constraints"

    def _hero_indices(self, plan: CaptionPlan) -> tuple[int, ...]:
        if self.composition_policy is not None and self.composition_policy.hero_span:
            span = self.composition_policy.hero_span
            if span[-1] < len(plan.caption.words):
                return span
            return ()
        if self.style_behavior.is_dynamic and getattr(plan, "primary_span", ()):
            return plan.primary_span
        candidate = plan.v3_hero_index if self.style_behavior.is_dynamic else None
        return (candidate,) if candidate is not None else ()

    @property
    def _is_creative_engine(self) -> bool:
        return bool(getattr(self.style, "creative_accent_roles", ()))

    def _resolved_line(self, word_index):
        return next((line for line in self.resolved_lines
                     if word_index in line.indices), None)

    def _resolved_path(self, plan, word_index):
        if self.resolved_word_styles:
            return self.resolved_word_styles[word_index].font_path
        line = self._resolved_line(word_index)
        if line is None:
            return None
        return (line.keyword_font_path if word_index in self._hero_indices(plan)
                else line.primary_font_path)

    def _resolve_base_font_role(self, plan: CaptionPlan, word_index: int) -> FontRole:
        if self.resolved_word_styles:
            return FontRole.PRIMARY
        if self.resolved_lines:
            return FontRole.HIGHLIGHT if word_index in self._hero_indices(plan) else FontRole.PRIMARY
        if plan.treatment_plan is not None and self._is_creative_engine:
            tp = plan.treatment_plan
            if tp.emphasis_span and word_index in tp.emphasis_span:
                from .._3_creative.planning.caption_treatment_director import TypographyRole
                if tp.typography_role == TypographyRole.ACCENT_NUMERIC or tp.emphasis_role == SemanticFontRole.NUMERIC:
                    return FontRole.NUMERIC
                elif tp.typography_role != TypographyRole.BASE_ONLY:
                    return FontRole.HIGHLIGHT
                return FontRole.PRIMARY
            elif tp.emphasis_span is None:
                return FontRole.PRIMARY
        if (
            self.composition_policy is not None
            and word_index in self._hero_indices(plan)
            and self.style.editorial_word_limit > 0
        ):
            return FontRole.HIGHLIGHT
        if (
            self.style_behavior.is_dynamic
            and word_index in self._hero_indices(plan)
            and self.style.editorial_word_limit > 0
        ):
            return FontRole.HIGHLIGHT
        return get_word_font_role(plan, word_index, self.style)

    def _font_role(self, plan: CaptionPlan, word_index: int) -> FontRole:
        role = self._resolve_base_font_role(plan, word_index)
        if role == FontRole.HIGHLIGHT:
            if self.composition_policy and self.composition_policy.hero_span:
                return role
            from .._3_creative.typography.typography import is_script_font
            highlight_font = getattr(self.style, "hero_font", "") or getattr(getattr(self.style, "font_pair", None), "highlight_font", "")
            if is_script_font(highlight_font) or is_script_font(getattr(self.style, "editorial_font_path", "")):
                hero_span = self._hero_indices(plan)
                # Never use script for the entire caption; fall back to primary
                if len(hero_span) >= len(plan.caption.words):
                    return FontRole.PRIMARY
                # Never use for long multi-word lines (> 2 words); fall back to primary
                if len(hero_span) > 2:
                    return FontRole.PRIMARY
        return role

    def get_composition_diagnostics(
        self,
        plan: CaptionPlan,
    ) -> CompositionDiagnostics | None:
        return self.composition_diagnostics.get(id(plan))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def measure_words_width(self, words: list[Word]) -> float:
        """Pixel width of a word sequence displayed on one primary-font line.

        Uses the resolved primary font and the same space_width as the layout
        engine.  Intended for width-aware chunking -- does not account for
        highlight-font scaling or line wrapping.
        """
        from .._3_creative.typography.display_text import format_display_tokens as _fmt
        if not words:
            return 0.0
        display = _fmt([w.text for w in words])
        total = 0.0
        for i, (word, token) in enumerate(zip(words, display)):
            text = token.text if token.text else word.text
            if not text:
                continue
            if i > 0 and token.space_before:
                total += self.space_width
            total += self.font.getlength(text)
        return total
    def build_states(self, words: list[Word]) -> list[SubtitleState]:
        """Convert transcribed words into a list of timed SubtitleStates."""
        if not words:
            return []

        mode = self.layout.mode
        if mode == "karaoke":
            return self._build_karaoke(words)
        elif mode == "word":
            return self._build_word(words)
        elif mode == "chunk":
            return self._build_chunk(words)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

    def build_dynamic_states(
        self,
        plans: list[CaptionPlan],
        placement_plans: list[PlacementPlan] | None = None,
    ) -> list[SubtitleState]:
        """Build stable, full-caption states with per-word dynamic emphasis."""
        states: list[SubtitleState] = []
        state_plans: list[CaptionPlan] = []
        placements = {}
        for item in placement_plans or []:
            placements.setdefault(id(item.caption_plan), item.placement)
        for plan_index, plan in enumerate(plans):
            if not plan.caption.words:
                continue
            engine = self._resolved_plan_engine(plan)
            # Phase 2D: Consume resolved MotionStylePlan from Layer 3 if already present.
            # If not present, resolve deterministically against this engine's final effective style.
            engine_motion_plan = getattr(plan, "motion_style_plan", None)
            if engine_motion_plan is None:
                from .._3_creative.motion.motion_style_plan import resolve_motion_style_plan
                engine_motion_plan = resolve_motion_style_plan(
                    plan, engine.style, is_creative_engine=engine._is_creative_engine,
                )

            positioned = engine._position_dynamic_caption(
                plan,
                placements.get(id(plan)),
            )
            positioned = engine._contain_dynamic_caption(plan, positioned)
            keywords = set(plan.keyword_indices)
            words = plan.caption.words

            if engine.style_behavior.is_dynamic:
                next_cap_start = engine._next_caption_start(plans, plan_index)
                last_word = words[-1]
                nominal_last_end = next_cap_start if next_cap_start is not None else last_word.end
                caption_end_bound = engine._dynamic_state_end(last_word, nominal_last_end, next_cap_start)
                caption_end_bound = min(caption_end_bound, plan.caption.end)
                if plan.hold_until is not None:
                    caption_end_bound = max(caption_end_bound, min(plan.hold_until, engine.video.duration))
                if next_cap_start is not None:
                    caption_end_bound = min(caption_end_bound, next_cap_start)

                if engine.style.speech_anchored_reveal and last_word.alignment_source == "wav2vec2-ctc":
                    # A single-letter CTC span may be only 20 ms. Give the final
                    # word a visible video frame after its onset; never move its
                    # onset earlier just to fit the acoustic end of the caption.
                    offset = max(0, engine_motion_plan.perceptual_word_offset_ms) / 1000.0
                    caption_end_bound = min(engine.video.duration, max(
                        plan.caption.end,
                        last_word.start + offset + max(.04, 1 / engine.video.fps),
                    ))
                    if next_cap_start is not None:
                        caption_end_bound = min(caption_end_bound, next_cap_start + offset)

                is_anchored = getattr(engine.style, "speech_anchored_reveal", False)
                if is_anchored:
                    calibrated_intervals = engine._v3_speech_anchored_intervals(
                        words, caption_end_bound, plans, plan_index,
                        min_duration=engine_motion_plan.minimum_state_duration_ms / 1000.0,
                        perceptual_offset_ms=engine_motion_plan.perceptual_word_offset_ms,
                    )
                else:
                    raw_delay = engine_motion_plan.word_reveal_delay_ms
                    delay = max(0.0, (raw_delay if raw_delay is not None else 0) / 1000.0)
                    legacy_intervals = engine._v3_calibrated_intervals(
                        words, caption_end_bound, delay,
                        min_duration=engine_motion_plan.minimum_state_duration_ms / 1000.0,
                    )
                    calibrated_intervals = []
                    for act_i, c_s, c_e, eff_d, is_cl in legacy_intervals:
                        calibrated_intervals.append((
                            act_i, c_s, c_e, words[act_i].start, words[act_i].start, 0.0, eff_d, is_cl,
                            "delay_clamped" if is_cl else ""
                        ))

                first_emitted_index = calibrated_intervals[0][0] if calibrated_intervals else None
                if (engine.composition_policy is not None
                        and engine.composition_policy.whole_caption_reveal
                        and calibrated_intervals):
                    # Reuse ordinary approved slots and V3 opacity execution;
                    # displaying a phrase never changes its source word timings.
                    block_states, _, _ = engine._v3_word_states(
                        plan, positioned, len(words)-1,
                        calibrated_intervals[0][1], caption_end_bound,
                        caption_entrance=True, motion_plan=engine_motion_plan)
                    states.extend(block_states)
                    state_plans.extend([plan] * len(block_states))
                    continue
                for active_index, c_start, c_end, aligned_s, prev_e, gap, _offset, clamped, clamp_reason in calibrated_intervals:
                    actual_visual_start = c_start
                    word_states, anim_dur, anim_status = engine._v3_word_states(
                        plan, positioned, active_index, c_start, c_end,
                        caption_entrance=(active_index == first_emitted_index),
                        motion_plan=engine_motion_plan,
                    )
                    states.extend(word_states)
                    state_plans.extend([plan] * len(word_states))
                    w = words[active_index]
                    engine.timing_diagnostics.append(WordTimingDiagnostic(
                        word=w.text,
                        raw_start=w.raw_start,
                        aligned_start=aligned_s,
                        visual_start=actual_visual_start,
                        previous_word_end=prev_e,
                        inter_word_gap=gap,
                        offset_applied=actual_visual_start - aligned_s,
                        was_clamped=clamped,
                        clamp_reason=clamp_reason,
                        reveal_animation_duration=round(anim_dur, 4),
                        animation_status=anim_status,
                        desired_visual_start=aligned_s + (
                            (engine_motion_plan.perceptual_word_offset_ms if is_anchored
                            else (engine_motion_plan.word_reveal_delay_ms or 0)) / 1000.0
                        ),
                        actual_visual_start=actual_visual_start,
                        effective_delay_ms=round((actual_visual_start - w.raw_start) * 1000.0, 2),
                        delay_clamped=clamped,
                    ))
                continue

            for active_index, active_word in enumerate(words):
                has_next_word = active_index + 1 < len(words)
                next_start = (
                    words[active_index + 1].start
                    if has_next_word
                    else engine._next_caption_start(plans, plan_index)
                )
                nominal_end = next_start if has_next_word else active_word.end
                end = engine._dynamic_state_end(
                    active_word,
                    nominal_end,
                    next_start,
                )

                if engine.style_behavior.is_polished:
                    if next_start is not None:
                        end = min(end, next_start)
                    states.extend(engine._v2_word_states(
                        plan, positioned, active_index, active_word.start, end,
                    ))
                elif engine.style_behavior.is_editorial:
                    duration = max(0.0, end - active_word.start)
                    # Discrete micro-states during word onset:
                    # 1.00 -> 1.035 -> 1.065 -> 1.05 settled over ~120-180ms
                    if engine.style.enable_animation and duration >= 0.16:
                        t0 = active_word.start
                        t1 = min(end, t0 + 0.05)
                        t2 = min(end, t0 + 0.11)
                        steps = [
                            (t0, t1, 0.40),
                            (t1, t2, 1.00),
                            (t2, end, 0.70),
                        ]
                    elif engine.style.enable_animation and duration >= 0.09:
                        t0 = active_word.start
                        t1 = min(end, t0 + 0.05)
                        steps = [
                            (t0, t1, 1.00),
                            (t1, end, 0.70),
                        ]
                    else:
                        steps = [(active_word.start, end, 0.70)]

                    for sub_start, sub_end, scale_factor in steps:
                        if sub_end <= sub_start:
                            continue
                        rendered: list[RenderedWord] = []
                        for word_index, template in positioned:
                            current = word_index == active_index
                            base_scale = (
                                engine.style.editorial_scale
                                if template.font_role == FontRole.HIGHLIGHT
                                else 1.0
                            )
                            if current:
                                scale = base_scale + engine.style.active_scale_delta * scale_factor
                            else:
                                scale = base_scale

                            rendered.append(RenderedWord(
                                text=template.text,
                                x=template.x,
                                y=template.y,
                                is_current=current,
                                is_important=template.is_important,
                                expression=template.expression,
                                scale=scale,
                                y_offset=0,
                                font_role=template.font_role,
                            ))

                        states.append(SubtitleState(
                            rendered_words=rendered,
                            start=sub_start,
                            end=sub_end,
                            caption_style=plan.style,
                        ))
                else:
                    rendered: list[RenderedWord] = []
                    for word_index, template in positioned:
                        important = word_index in keywords
                        current = word_index == active_index
                        expression = plan.expression_for(word_index)
                        important = important or expression is not ExpressionType.NONE
                        scale = resolve_word_scale(
                            plan.style,
                            plan.tone,
                            expression,
                            is_active=current,
                            legacy_keyword=(
                                word_index in keywords
                                and expression is ExpressionType.NONE
                            ),
                        )

                        rendered.append(RenderedWord(
                            text=template.text,
                            x=template.x,
                            y=template.y,
                            is_current=current,
                            is_important=important,
                            expression=expression,
                            scale=scale,
                            y_offset=(
                                int(round(
                                    engine.style.font_size
                                    * plan.style.active_y_offset_frac
                                ))
                                if current
                                else 0
                            ),
                            font_role=FontRole.PRIMARY,
                        ))

                    states.append(SubtitleState(
                        rendered_words=rendered,
                        start=active_word.start,
                        end=end,
                        caption_style=plan.style,
                    ))
        if self.style_behavior.is_dynamic and states:
            held_input = list(states)
            # Hold only revealed text until the next aligned caption appears.
            # Leave the initial silence intact and hold the last caption to EOF.
            states = [replace(state, end=states[index + 1].start)
                      if index + 1 < len(states) else replace(state, end=self.video.duration)
                      for index, state in enumerate(states)]
            # A template hold ends a block's final state early across long gaps.
            states = [replace(state, end=min(state.end, max(original.end, plan.hold_until)))
                      if plan.hold_until is not None and (index + 1 == len(states)
                                                          or state_plans[index + 1] is not plan)
                      else state
                      for index, (state, original, plan) in enumerate(zip(states, held_input, state_plans))]
            # A held phrase can span a cut. Translate its already revealed text
            # at that cut without restarting animations or revealing more words.
            schedules = {}
            for item in placement_plans or []:
                if item.display_start is not None:
                    schedules.setdefault(id(item.caption_plan), []).append(item)
            moved = []
            for state, plan in zip(states, state_plans):
                schedule = sorted(schedules.get(id(plan), []), key=lambda p: p.display_start)
                if not schedule:
                    moved.append(state)
                    continue
                boundaries = [state.start] + [p.display_start for p in schedule
                                              if state.start < p.display_start < state.end] + [state.end]
                origin = placements[id(plan)]
                for start, end in zip(boundaries, boundaries[1:]):
                    segment = next((p for p in reversed(schedule) if p.display_start <= start), schedule[0])
                    dx, dy = segment.placement.x - origin.x, segment.placement.y - origin.y
                    moved.append(replace(state, start=start, end=end, rendered_words=[
                        replace(w, x=w.x + dx, y=w.y + dy) for w in state.rendered_words]))
            states = moved
        return states

    def _v2_word_states(
        self, plan: CaptionPlan, positioned: list[tuple[int, RenderedWord]],
        active_index: int, start: float, end: float,
    ) -> list[SubtitleState]:
        """Small monotonic onset; never reserve time beyond this word slot."""
        duration = end - start
        if duration <= 0:
            return []
        if not self.style.enable_animation or duration < 0.10:
            steps = [(start, end, 0.0, 1.0)]
        elif duration < 0.18:
            steps = [(start, start + 0.05, 0.0, 0.94),
                     (start + 0.05, end, 1.0, 1.0)]
        else:
            steps = [(start, start + 0.05, 0.0, 0.94),
                     (start + 0.05, start + 0.10, 0.5, 0.98),
                     (start + 0.10, end, 1.0, 1.0)]
        result = []
        for sub_start, sub_end, factor, opacity in steps:
            rendered = []
            for index, template in positioned:
                active = index == active_index
                base = (self.style.editorial_scale
                        if template.font_role is FontRole.HIGHLIGHT else self.style.normal_scale)
                rendered.append(replace(
                    template, is_current=active,
                    scale=base + (self.style.active_scale_delta * factor if active else 0),
                    opacity=opacity if active else 1.0,
                ))
            result.append(SubtitleState(rendered, sub_start, sub_end, plan.style))
        return result

    def _v3_calibrated_intervals(
        self,
        words: list[Word],
        caption_end_bound: float,
        delay: float,
        min_duration: float = 0.030,
    ) -> list[tuple[float, float, float, bool]]:
        """Compute safe, non-inverted visual reveal intervals for words in a caption."""
        M = len(words)
        if M == 0:
            return []
        if delay <= 0:
            intervals = []
            for i, w in enumerate(words):
                s = w.start
                e = words[i + 1].start if i + 1 < M else caption_end_bound
                if s >= caption_end_bound:
                    continue
                if e > caption_end_bound:
                    e = caption_end_bound
                if e <= s:
                    continue
                intervals.append((i, s, e, 0.0, False))
            return intervals

        total_avail = caption_end_bound - words[0].start
        if total_avail <= 0:
            return [(i, w.start, caption_end_bound, 0.0, True) for i, w in enumerate(words)]

        effective_min_dur = min(min_duration, total_avail / (M + 1)) if total_avail < M * min_duration else min_duration

        # Backward pass: compute safe upper bounds
        safe_upper = [0.0] * M
        safe_upper[-1] = caption_end_bound - effective_min_dur
        for i in range(M - 2, -1, -1):
            safe_upper[i] = safe_upper[i + 1] - effective_min_dur

        # Forward pass: compute calibrated starts
        calibrated_starts = [0.0] * M
        effective_delays = [0.0] * M
        is_clamped = [False] * M

        for i in range(M):
            raw_start = words[i].start
            desired = raw_start + delay

            if i == 0:
                min_allowed = raw_start
            else:
                min_allowed = max(raw_start, calibrated_starts[i - 1] + effective_min_dur)

            max_allowed = max(min_allowed, safe_upper[i])
            actual = min(max(desired, min_allowed), max_allowed)
            actual = max(raw_start, actual)

            calibrated_starts[i] = actual
            effective_delays[i] = actual - raw_start
            is_clamped[i] = abs(effective_delays[i] - delay) > 1e-4

        intervals = []
        for i in range(M):
            start = calibrated_starts[i]
            end = calibrated_starts[i + 1] if i + 1 < M else caption_end_bound
            if start >= caption_end_bound:
                continue
            if end > caption_end_bound:
                end = caption_end_bound
            if end <= start:
                continue
            intervals.append((i, start, end, effective_delays[i], is_clamped[i]))
        return intervals

    def _v3_speech_anchored_intervals(
        self,
        words: list[Word],
        caption_end_bound: float,
        plans: list[CaptionPlan],
        plan_index: int,
        min_duration: float = 0.030,
        perceptual_offset_ms: float | None = None,
    ) -> list[tuple[int, float, float, float, float, float, float, bool, str]]:
        """Speech-anchored visual timing preserving genuine acoustic pauses."""
        M = len(words)
        if M == 0:
            return []

        offset_ms = (
            perceptual_offset_ms
            if perceptual_offset_ms is not None
            else 30
        )
        perceptual_offset = offset_ms / 1000.0
        total_avail = caption_end_bound - words[0].start
        effective_min_dur = min(min_duration, total_avail / (M + 1)) if total_avail < M * min_duration else min_duration

        safe_upper = [0.0] * M
        safe_upper[-1] = caption_end_bound - effective_min_dur
        for i in range(M - 2, -1, -1):
            safe_upper[i] = safe_upper[i + 1] - effective_min_dur

        visual_starts = [0.0] * M
        was_clamped = [False] * M
        clamp_reasons = [""] * M

        for i in range(M):
            w = words[i]
            aligned_s = w.aligned_start if w.aligned_start is not None else w.start
            raw_s = w.start
            desired = aligned_s + perceptual_offset

            # Crowded captions must not pull a word back into acoustic silence.
            min_allowed = max(raw_s, aligned_s)
            if i > 0:
                min_allowed = max(min_allowed, visual_starts[i - 1] + effective_min_dur)

            max_allowed = max(min_allowed, safe_upper[i])
            actual = min(max(desired, min_allowed), max_allowed)
            actual = max(raw_s, actual)

            visual_starts[i] = actual
            if abs(actual - desired) > 1e-4:
                was_clamped[i] = True
                clamp_reasons[i] = "crowded_previous_word" if actual > desired else "caption_boundary"
            else:
                was_clamped[i] = False
                clamp_reasons[i] = ""

        intervals = []
        for i in range(M):
            start = visual_starts[i]
            end = visual_starts[i + 1] if i + 1 < M else caption_end_bound
            if start >= caption_end_bound:
                continue
            if end > caption_end_bound:
                end = caption_end_bound
            if end <= start:
                continue

            w = words[i]
            aligned_s = w.aligned_start if w.aligned_start is not None else w.start
            if i > 0:
                prev_e = words[i - 1].aligned_end if words[i - 1].aligned_end is not None else words[i - 1].end
            elif plan_index > 0 and plans[plan_index - 1].caption.words:
                prev_w = plans[plan_index - 1].caption.words[-1]
                prev_e = prev_w.aligned_end if prev_w.aligned_end is not None else prev_w.end
            else:
                prev_e = 0.0

            gap = max(0.0, aligned_s - prev_e)
            offset = start - aligned_s
            intervals.append((
                i, start, end, aligned_s, prev_e, gap, offset, was_clamped[i], clamp_reasons[i],
            ))
        return intervals

    def _v3_word_states(
        self, plan, positioned, active_index, start, end, *, caption_entrance=False, motion_plan=None,
    ) -> tuple[list[SubtitleState], float, str]:
        """Reveal into final slots; the initial visible prefix owns the entrance."""
        duration = end - start
        if duration <= 0:
            return [], 0.0, "skipped"
        definition = DYNAMIC_STYLE_DEFAULTS
        role = self._font_role(plan, active_index)
        highlight = role in (FontRole.HIGHLIGHT, FontRole.NUMERIC)
        if self.resolved_word_styles and active_index in plan.primary_span:
            # Explicit per-word typography intentionally bypasses font-role
            # substitution. It must not also discard the approved emphasis
            # reveal. Font/color/size still come solely from resolved styles.
            highlight = True
        # Phase 2D: Consume resolved MotionStylePlan from Layer 3.
        # If motion_plan was not passed in, consume plan.motion_style_plan if available,
        # otherwise resolve deterministically from self.style.
        if motion_plan is None:
            motion_plan = getattr(plan, "motion_style_plan", None)
        if motion_plan is None:
            from .._3_creative.motion.motion_style_plan import resolve_motion_style_plan
            motion_plan = resolve_motion_style_plan(plan, self.style, is_creative_engine=self._is_creative_engine)

        nominal_reveal = (
            motion_plan.highlight_reveal_duration_ms / 1000.0
            if highlight
            else motion_plan.word_reveal_duration_ms / 1000.0
        )
        scale_start = (
            motion_plan.highlight_reveal_scale
            if highlight
            else motion_plan.normal_reveal_scale
        )

        caption_enter = caption_entrance and motion_plan.caption_enter_enabled
        nominal_enter = motion_plan.caption_enter_duration_ms / 1000.0
        reveal_kind = motion_plan.highlight_reveal_kind if highlight else "fade"
        # Character slicing is limited to simple Latin text; shaped scripts
        # retain whole-word reveals so combining marks and ligatures stay intact.
        if reveal_kind == "typewriter" and not plan.caption.words[active_index].text.isascii():
            reveal_kind = "fade"

        if (not motion_plan.enable_animation or duration < 0.10
                or (nominal_enter if caption_enter else nominal_reveal) <= 0):
            steps = [(start, end, 1.0, 1.0, 0, False, 1.0)]
            anim_dur = 0.0
            anim_status = "skipped"
        else:
            nominal = nominal_enter if caption_enter else nominal_reveal
            # Speech-aligned words need to be readable on their onset frame;
            # a long fade makes correctly timed reveals look late.
            explicit_fade = motion_plan.reveal_opacity_start is not None
            max_reveal = 0.09 if self.style.speech_anchored_reveal and not explicit_fade else nominal
            anim_dur = min(nominal, max_reveal, duration * .75)
            anim_status = "full" if anim_dur >= nominal - 1e-4 else "shortened"
            initial_scale = motion_plan.caption_enter_scale_start if caption_enter else scale_start
            max_y_shift = (max(2, round(self.style.font_size * motion_plan.caption_enter_y_offset_ratio))
                           if caption_enter and motion_plan.caption_enter_y_offset_ratio > 0 else 0)
            # Ease through intermediate frames instead of jumping from a dim
            # image to full opacity. The next word's onset remains unchanged.
            count = max(3, ceil(anim_dur * max(30, self.video.fps)))
            steps = []
            for index in range(count):
                progress = index / count
                eased = (css_ease(progress) if motion_plan.reveal_easing == "css-ease"
                         else 1 - (1 - progress) ** 2)
                scale_factor = initial_scale + (1 - initial_scale) * eased
                if reveal_kind == "bounce":
                    # Two-stage settle stays within the measured final slot.
                    scale_factor = (0.90 + 0.10 * min(1.0, progress / 0.45)
                                    if progress < 0.45 else 0.97 + 0.03 * eased)
                elif reveal_kind == "typewriter":
                    scale_factor = 1.0
                elif reveal_kind == "pop":
                    scale_factor = scale_start + (1 - scale_start) * eased
                steps.append((
                    start + anim_dur * progress,
                    start + anim_dur * (index + 1) / count,
                    scale_factor,
                    (motion_plan.reveal_opacity_start
                     + (1 - motion_plan.reveal_opacity_start) * eased) if explicit_fade
                    else (0.65 + 0.35 * eased) if self.style.speech_anchored_reveal
                    else (.25 + .75 * eased),
                    round(max_y_shift * (1 - eased)),
                    caption_enter, progress,
                ))
            steps.append((start + anim_dur, end, 1.0, 1.0, 0, False, 1.0))

        phrase_span = self._phrase_accumulation_span(plan)
        phrase_span_indices = set(phrase_span)
        is_phrase_completing = bool(phrase_span) and active_index == phrase_span[-1]

        settle_rate = motion_plan.settle_rate

        decorations = self._position_dividers(plan, positioned)
        result = []
        for sub_start, sub_end, factor, opacity, y_shift, is_enter, progress in steps:
            visible = []
            for index, template in positioned:
                row = self._resolved_line(index)
                block_reveal = row is not None and row.reveal_at_block_start
                if index > active_index and not block_reveal:
                    continue
                active = (index == active_index) and not block_reveal
                if template.font_role is FontRole.HIGHLIGHT:
                    base = self.style.editorial_scale
                elif template.font_role is FontRole.NUMERIC:
                    base = min(self.style.editorial_scale, self.style.normal_scale * 1.15)
                elif template.is_important and self.style_behavior.is_dynamic and bool(self.style.creative_accent_roles):
                    base = min(self.style.editorial_scale, self.style.normal_scale * 1.25)
                else:
                    base = self.style.normal_scale


                if self.resolved_lines or self.resolved_word_styles:
                    base = self._dynamic_word_max_scale(plan, index)

                w_obj = plan.caption.words[index]
                w_raw_s = w_obj.start
                w_raw_e = w_obj.end
                w_aligned_s = w_obj.aligned_start if w_obj.aligned_start is not None else w_raw_s
                w_aligned_e = w_obj.aligned_end if w_obj.aligned_end is not None else w_raw_e
                w_conf = getattr(w_obj, "confidence", 1.0)
                # Phase 2D: consume perceptual_word_offset_ms from the resolved
                # MotionStylePlan so execution truth matches the motion authority.
                offset_ms = motion_plan.perceptual_word_offset_ms
                w_rev_t = w_obj.visual_reveal_time(offset_ms) if hasattr(w_obj, "visual_reveal_time") else (w_aligned_s + offset_ms / 1000.0)
                if block_reveal or (self.composition_policy is not None and self.composition_policy.whole_caption_reveal):
                    w_rev_t = plan.caption.start + max(0., offset_ms) / 1000.

                if is_phrase_completing and index in phrase_span_indices:
                    # The final phrase token still owns its opacity clock. The
                    # entire now-visible phrase shares one subtle scale settle;
                    # no future token is added by this branch.
                    settle_factor = 1.0 + (factor - 1.0) * settle_rate
                    word_scale = base * settle_factor
                    word_opacity = opacity if active else 1.0
                    word_y_shift = 0
                elif is_enter:
                    word_scale = base * factor
                    word_opacity = opacity
                    word_y_shift = y_shift
                elif active:
                    word_scale = base * factor
                    word_opacity = opacity
                    word_y_shift = 0
                else:
                    word_scale = base
                    word_opacity = 1.0
                    word_y_shift = 0

                visible.append(replace(
                    template,
                    is_current=active,
                    resolved_color=(self.style.highlight_color
                        if active and index in plan.primary_span else self.style.font_color)
                        if self.style.accent_active_only else template.resolved_color,
                    scale=word_scale,
                    opacity=word_opacity,
                    y_offset=word_y_shift,
                    raw_start=w_raw_s,
                    raw_end=w_raw_e,
                    asr_start=w_obj.asr_start if w_obj.asr_start is not None else w_raw_s,
                    asr_end=w_obj.asr_end if w_obj.asr_end is not None else w_raw_e,
                    aligned_start=w_aligned_s,
                    aligned_end=w_aligned_e,
                    confidence=w_conf,
                    visual_reveal_time=w_rev_t,
                    visible_characters=(
                        max(1, ceil(len(template.text) * progress))
                        if active and reveal_kind == "typewriter" and progress < 1.0
                        else None
                    ),
                ))
            result.append(SubtitleState(
                rendered_words=visible,
                start=sub_start,
                end=sub_end,
                caption_style=plan.style,
                is_caption_entrance=is_enter,
                caption_enter_progress=progress,
                decoration_lines=decorations,
            ))
        return result, anim_dur, anim_status

    def _position_dividers(self, plan, positioned):
        if not any(row.divider_after for row in self.resolved_lines):
            return ()
        from .text_measurement import measure_rendered_word_bounds
        slots = {i: replace(w, scale=self._dynamic_word_max_scale(plan, i)) for i,w in positioned}
        rows = [tuple(measure_rendered_word_bounds(self.style, slots[i]) for i in row.indices)
                for row in self.resolved_lines]
        all_bounds = [b for group in rows for b in group]
        center = (min(b[0] for b in all_bounds) + max(b[2] for b in all_bounds))/2
        available = min(self.area_width, self.constraints.safe_area.width - 2*shadow_padding(self.style))
        decorations = []
        for i,row in enumerate(self.resolved_lines[:-1]):
            if not row.divider_after:
                continue
            width = min(available * row.divider_width_ratio, self.video.width-2*self.layout.margin_x)
            upper = max(b[3] for b in rows[i])
            lower = min(b[1] for b in rows[i+1])
            # Keep the structural rail immediately below the headline, reserving
            # the remainder of the gap as intentional negative space.
            y = round(upper + min((lower-upper)*.25, self.style.font_size*.55))
            decorations.append(ResolvedDecorationLine(round(center-width/2), round(center+width/2),
                               y, max(1,round(self.style.font_size*row.divider_thickness_em)),
                               row.primary_color))
        return tuple(decorations)

    def _phrase_accumulation_span(self, plan: CaptionPlan) -> tuple[int, ...]:
        """Return a safe phrase span, or empty to preserve WORD reveal.

        Composition has already measured and positioned the complete caption
        before word states are created. Reuse that result instead of adding a
        second layout path for phrase accumulation.
        """
        policy = self.composition_policy
        if (
            not self.style_behavior.is_dynamic
            or policy is None
            or not policy.phrase_accumulate
            or not self.style.enable_animation
        ):
            return ()
        span = self._hero_indices(plan)
        if len(span) < 2 or tuple(range(span[0], span[-1] + 1)) != span:
            return ()
        diagnostics = self.get_composition_diagnostics(plan)
        if diagnostics is None or len(diagnostics.resolved_lines) > min(2, self.layout.max_lines):
            return ()
        left, top, right, bottom = diagnostics.layout_bbox
        if left < 0 or top < 0 or right > self.video.width or bottom > self.video.height:
            return ()
        return span

    def get_timing_diagnostics_summary(self) -> dict:
        """Aggregate summary of word reveal timing calibration."""
        if not self.timing_diagnostics:
            return {}
        eff_delays = [d.effective_delay_ms for d in self.timing_diagnostics]
        offsets = [(d.visual_start - d.aligned_start) * 1000.0 for d in self.timing_diagnostics]
        import statistics

        mean_offset = statistics.mean(offsets) if offsets else 0.0
        median_offset = statistics.median(offsets) if offsets else 0.0
        sorted_offsets = sorted(offsets)
        p95_idx = int(round(0.95 * (len(sorted_offsets) - 1))) if sorted_offsets else 0
        p95_offset = sorted_offsets[p95_idx] if sorted_offsets else 0.0

        words_before_onset = sum(1 for d in self.timing_diagnostics if d.visual_start < d.aligned_start - 1e-4)

        pauses_gt_200 = [d for d in self.timing_diagnostics if d.inter_word_gap >= 0.200]
        pauses_preserved = sum(1 for d in pauses_gt_200 if d.visual_start >= d.aligned_start - 1e-4)
        pct_preserved = (pauses_preserved / len(pauses_gt_200) * 100.0) if pauses_gt_200 else 100.0

        clamped_words = [d for d in self.timing_diagnostics if d.was_clamped]
        # Phase 2D Stage 3: Use executed diagnostic records for true clamp calculation.
        # Desired visual start already encodes each caption's resolved motion plan offset.
        mean_clamp = statistics.mean([abs(d.visual_start - d.desired_visual_start) * 1000.0 for d in clamped_words]) if clamped_words else 0.0

        shortened = sum(1 for d in self.timing_diagnostics if d.animation_status == "shortened")
        skipped = sum(1 for d in self.timing_diagnostics if d.animation_status == "skipped")
        full = sum(1 for d in self.timing_diagnostics if d.animation_status == "full")

        requested_delay_ms = (
            round(statistics.mean([abs(d.desired_visual_start - d.aligned_start) * 1000.0 for d in self.timing_diagnostics]), 2)
            if self.timing_diagnostics
            else (getattr(self.style, "perceptual_word_offset_ms", 30) if getattr(self.style, "speech_anchored_reveal", False) else getattr(self.style, "word_reveal_delay_ms", 0))
        )

        return {
            "requested_delay_ms": requested_delay_ms,
            "total_words": len(self.timing_diagnostics),
            "mean_visual_offset_ms": round(mean_offset, 2),
            "median_visual_offset_ms": round(median_offset, 2),
            "p95_visual_offset_ms": round(p95_offset, 2),
            "words_before_onset": words_before_onset,
            "total_pauses_gt_200": len(pauses_gt_200),
            "pauses_preserved": pauses_preserved,
            "pct_pauses_preserved": round(pct_preserved, 1),
            "num_animations_full": full,
            "num_animations_shortened": shortened,
            "num_animations_skipped": skipped,
            "num_timing_clamps": len(clamped_words),
            "mean_clamp_amount_ms": round(mean_clamp, 2),
            "mean_effective_delay_ms": round(statistics.mean(eff_delays), 2) if eff_delays else 0.0,
            "median_effective_delay_ms": round(statistics.median(eff_delays), 2) if eff_delays else 0.0,
            "num_clamped": len(clamped_words),
            "pct_clamped": round(len(clamped_words) / len(self.timing_diagnostics) * 100.0, 1) if self.timing_diagnostics else 0.0,
        }

    def _v3_vertical_bounds(self, plan):
        from math import floor, ceil
        bounds = [measure_word(self.style, "Ayg", FontRole.PRIMARY, self.style.normal_scale).bbox]
        for index, token in enumerate(self._dynamic_display_tokens(plan)):
            role = self._font_role(plan, index)
            base = self._dynamic_word_max_scale(plan, index)
            # Include onset font rounding as well as the final script ink.
            highlight_start = (
                self.style.highlight_reveal_scale_start
                if self.style.highlight_reveal_scale_start is not None
                else DYNAMIC_STYLE_DEFAULTS.highlight_reveal_scale
            )
            for factor in (
                1.0,
                highlight_start
                if role is FontRole.HIGHLIGHT
                else DYNAMIC_STYLE_DEFAULTS.normal_reveal_scale,
            ):
                bounds.append(measure_word(self.style, token.text, role, base * factor, self._resolved_path(plan, index)).bbox)
        return floor(min(b[1] for b in bounds)), ceil(max(b[3] for b in bounds)), shadow_padding(self.style)

    def _dynamic_state_end(
        self,
        word: Word,
        nominal_end: float,
        boundary: float | None,
    ) -> float:
        """Return a positive state end without crossing a later boundary."""
        if word.end > word.start:
            return nominal_end

        minimum_end = word.start + MIN_DYNAMIC_STATE_DURATION
        end = minimum_end
        if boundary is not None and boundary > word.start:
            end = min(end, boundary)
        return end

    @staticmethod
    def _next_caption_start(
        plans: list[CaptionPlan],
        plan_index: int,
    ) -> float | None:
        for next_plan in plans[plan_index + 1:]:
            if next_plan.caption.words:
                return next_plan.caption.start
        return None

    # ------------------------------------------------------------------
    # Mode: karaoke (build-up)
    # ------------------------------------------------------------------

    def _build_karaoke(self, words: list[Word]) -> list[SubtitleState]:
        pages = self._paginate(words)
        states: list[SubtitleState] = []

        for page in pages:
            all_page_words = page.all_words
            for word_idx, current_word in enumerate(all_page_words):
                visible_words = all_page_words[: word_idx + 1]
                visible_lines = self._wrap_words(visible_words)

                start = current_word.start
                # End time: next word's start, or last word's end for final word
                if word_idx + 1 < len(all_page_words):
                    end = all_page_words[word_idx + 1].start
                else:
                    end = current_word.end

                rendered = self._position_lines(
                    visible_lines,
                    highlight_word_index=word_idx,
                    total_lines_hint=len(self._wrap_words(all_page_words)),
                )
                states.append(SubtitleState(
                    rendered_words=rendered, start=start, end=end,
                ))

        return states

    # ------------------------------------------------------------------
    # Mode: word (one at a time)
    # ------------------------------------------------------------------

    def _build_word(self, words: list[Word]) -> list[SubtitleState]:
        states: list[SubtitleState] = []
        for w in words:
            rw = self._center_single_word(w.text)
            states.append(SubtitleState(
                rendered_words=[rw], start=w.start, end=w.end,
            ))
        return states

    # ------------------------------------------------------------------
    # Mode: chunk (N words at a time)
    # ------------------------------------------------------------------

    def _build_chunk(self, words: list[Word]) -> list[SubtitleState]:
        n = max(1, self.layout.words_per_chunk)
        states: list[SubtitleState] = []

        for i in range(0, len(words), n):
            chunk = words[i : i + n]
            chunk_end = chunk[-1].end

            for word_idx, current_word in enumerate(chunk):
                start = current_word.start
                end = chunk[word_idx + 1].start if word_idx + 1 < len(chunk) else chunk_end

                lines = self._wrap_words(chunk)
                rendered = self._position_lines(
                    lines, highlight_word_index=word_idx,
                )
                states.append(SubtitleState(
                    rendered_words=rendered, start=start, end=end,
                ))

        return states

    # ------------------------------------------------------------------
    # Text wrapping
    # ------------------------------------------------------------------

    def _paginate(self, words: list[Word]) -> list[Page]:
        """Split words into pages of max_lines each."""
        all_lines = self._wrap_words(words)
        max_l = max(1, self.layout.max_lines)
        pages: list[Page] = []

        for i in range(0, len(all_lines), max_l):
            page_lines = all_lines[i : i + max_l]
            pages.append(Page(lines=page_lines))

        return pages

    def _wrap_words(self, words: list[Word]) -> list[Line]:
        """Wrap words into lines that fit the subtitle area width.

        If ``words_per_line`` is set, use a fixed word count per line.
        Otherwise, greedily fill lines based on pixel width.
        """
        if self.layout.words_per_line is not None:
            return self._wrap_fixed(words)
        return self._wrap_auto(words)

    def _wrap_auto(self, words: list[Word]) -> list[Line]:
        lines: list[Line] = []
        current_line: list[Word] = []
        current_width = 0.0

        for word in words:
            word_width = self._word_slot_width(word.text)
            needed = word_width + (self.space_width if current_line else 0)

            if current_width + needed > self.area_width * 0.95 and current_line:
                lines.append(Line(words=list(current_line)))
                current_line = [word]
                current_width = word_width
            else:
                current_line.append(word)
                current_width += needed

        if current_line:
            lines.append(Line(words=list(current_line)))

        return lines

    def _wrap_fixed(self, words: list[Word]) -> list[Line]:
        n = max(1, self.layout.words_per_line or 1)
        lines: list[Line] = []
        for i in range(0, len(words), n):
            lines.append(Line(words=words[i : i + n]))
        return lines

    def _position_dynamic_caption(
        self,
        plan: CaptionPlan,
        placement: Placement | None = None,
    ) -> list[tuple[int, RenderedWord]]:
        """Position a caption using maximum-scale slots to prevent reflow."""
        lines, reserve_font, line_height, block_width, block_height = (
            self._dynamic_caption_geometry(plan)
        )
        display_tokens = self._dynamic_display_tokens(plan)

        if not self.style_behavior.is_dynamic:
            if placement is not None:
                block_left = placement.x
                block_top = placement.y
            else:
                block_left = self.area_x_start + (self.area_width - block_width) / 2
                block_top = self._fixed_block_top(block_height)
            block_left = max(0, min(block_left, self.video.width - block_width))
            block_top = max(0, min(block_top, self.video.height - block_height))
        else:
            if placement is not None:
                anchor_name = placement.name
                anchor_center_x = placement.x + placement.width / 2.0
                block_top = placement.y
            else:
                anchor_name = self.layout.position
                anchor_center_x = self.area_x_start + self.area_width / 2.0
                block_top = self._fixed_block_top(block_height)
            block_top = max(0, min(block_top, self.video.height - block_height))

            is_left_anchor = (
                anchor_name in (LEFT_MIDDLE, "middle-left", "bottom-left")
                or "left" in anchor_name.lower()
            )
            is_right_anchor = (
                anchor_name in (RIGHT_MIDDLE, "middle-right", "bottom-right")
                or "right" in anchor_name.lower()
            )
            is_center_anchor = not (is_left_anchor or is_right_anchor)

        normal_total = sum(self.font.getmetrics())
        reserve_total = sum(reserve_font.getmetrics())
        vertical_padding = max(0, (reserve_total - normal_total) // 2)
        if self.style_behavior.is_dynamic:
            top, _bottom, padding = self._v3_vertical_bounds(plan)
            vertical_padding = padding - top
        elif self.style_behavior.is_polished:
            top, _bottom, padding = self._v2_vertical_bounds(plan)
            vertical_padding = padding - top
        positioned: list[tuple[int, RenderedWord]] = []

        for line_index, line in enumerate(lines):
            widths = [
                self._dynamic_slot_width(
                    display_tokens[word_index].text,
                    plan,
                    word_index,
                )
                for word_index, word in line
            ]
            gaps = [
                self._word_gap(line[offset - 1][0], word_index)
                if offset > 0 and display_tokens[word_index].space_before
                else 0.0
                for offset, (word_index, _word) in enumerate(line)
            ]
            line_width = sum(widths) + sum(gaps)

            if not self.style_behavior.is_dynamic:
                cursor_x = block_left + (block_width - line_width) / 2
            elif is_center_anchor:
                line_cursor_x = anchor_center_x - line_width / 2.0
                if self.style.font_pair is not None and bool(self.style.creative_accent_roles):
                    line_has_highlight = any(self._font_role(plan, w_idx) == FontRole.HIGHLIGHT for w_idx, _ in line)
                    if line_has_highlight:
                        from .._3_creative.typography.typography import FONT_REGISTRY, FONT_PAIRS
                        pair_obj = self.style.font_pair
                        if isinstance(pair_obj, str):
                            pair_obj = FONT_PAIRS.get(pair_obj)
                        if pair_obj and hasattr(pair_obj, "highlight_font"):
                            cfg = FONT_REGISTRY.get(pair_obj.highlight_font)
                            if cfg and cfg.optical_center_x_offset_frac:
                                line_cursor_x += cfg.optical_center_x_offset_frac * line_width
                cursor_x = max(0.0, min(line_cursor_x, float(self.video.width) - line_width))
            elif placement is not None and placement.text_alignment == "left":
                cursor_x = max(0.0, min(float(placement.x), float(self.video.width) - line_width))
            elif placement is not None and placement.text_alignment == "right":
                line_right = placement.x + placement.width
                cursor_x = max(0.0, min(line_right - line_width, float(self.video.width) - line_width))
            elif is_right_anchor:
                if placement is not None:
                    line_right = placement.x + placement.width
                    cursor_x = max(0.0, min(line_right - line_width, float(self.video.width) - line_width))
                else:
                    cursor_x = max(0.0, self.area_x_start + self.area_width - line_width)
            else:
                if placement is not None:
                    cursor_x = max(0.0, min(float(placement.x), float(self.video.width) - line_width))
                else:
                    cursor_x = self.area_x_start

            if self.resolved_lines:
                alignment = self.resolved_lines[line_index].alignment
                inset = shadow_padding(self.style)
                left = placement.x if placement is not None else anchor_center_x - block_width / 2.
                width = placement.width if placement is not None else block_width
                if alignment == "justify":
                    # CSS space-between across the block's widest row; a lone
                    # word stays at the row start.
                    spare = max(0., block_width - sum(widths))
                    gaps = [0.] + [spare / max(1, len(line) - 1)] * (len(line) - 1)
                    line_width = block_width
                indent = self.resolved_lines[line_index].indent_em * self.style.font_size
                cursor_x = (left + inset + indent if alignment == "left" else
                            left + width - inset - line_width if alignment == "right" else
                            left + (width - line_width) / 2)
            line_y = block_top + line_index * line_height + vertical_padding
            if self.resolved_lines and self.style_behavior.is_dynamic:
                row_offsets, _height = self._resolved_row_geometry(plan, lines)
                line_y = block_top + row_offsets[line_index]

            normal_asc, normal_desc = self.font.getmetrics()
            ed_asc, ed_desc = self.editorial_font.getmetrics()
            baseline_y_offset = normal_asc - ed_asc

            for (word_index, word), slot_width, gap in zip(line, widths, gaps):
                cursor_x += gap
                text = display_tokens[word_index].text
                role = self._font_role(plan, word_index)
                base_font = self.editorial_font if role == FontRole.HIGHLIGHT else self.font
                normal_width = base_font.getlength(text)
                word_y = int(line_y + (baseline_y_offset if role == FontRole.HIGHLIGHT else 0))
                if self.style_behavior.paired_geometry:
                    word_y = int(line_y)  # Typography metadata supplies optical shifts.
                is_important = (
                    word_index in plan.keyword_indices
                    or any(word_index in sp for sp in getattr(plan, "keyword_spans", ()))
                    or (word_index == 0 and bool(self.style.creative_accent_roles))
                    or (word_index < len(plan.semantic_font_roles)
                        and plan.semantic_font_roles[word_index] in (
                            SemanticFontRole.KEYWORD, SemanticFontRole.NUMERIC
                        ))
                    or plan.expression_for(word_index)
                    is not ExpressionType.NONE
                )

                if self.resolved_word_styles:
                    resolved_fill = self.resolved_word_styles[word_index].color
                elif self.resolved_lines:
                    resolved_fill = (
                        self._resolved_line(word_index).keyword_color
                        if role == FontRole.HIGHLIGHT
                        else self._resolved_line(word_index).primary_color
                    )
                else:
                    is_accent = (
                        role in (FontRole.HIGHLIGHT, FontRole.NUMERIC)
                        or (is_important and bool(getattr(self.style, "creative_accent_roles", ())))
                    )
                    resolved_fill = self.style.highlight_color if is_accent else self.style.font_color

                if role in (FontRole.HIGHLIGHT, FontRole.NUMERIC):
                    resolved_glow = self.style.white_glow_highlight_alpha
                elif is_important and bool(getattr(self.style, "creative_accent_roles", ())):
                    resolved_glow = round(self.style.white_glow_highlight_alpha * 0.50)
                else:
                    resolved_glow = self.style.white_glow_alpha

                positioned.append((
                    word_index,
                    RenderedWord(
                        text=text,
                        resolved_font_path=self._resolved_path(plan, word_index),
                        resolved_color=resolved_fill,
                        resolved_blend_mode=(self.resolved_word_styles[word_index].blend_mode
                                             if self.resolved_word_styles else None),
                        resolved_weight_boost=(self.resolved_word_styles[word_index].weight_boost
                                               if self.resolved_word_styles else 0),
                        resolved_glow_alpha=resolved_glow,
                        x=(int(cursor_x + slot_width / 2) if self.style_behavior.paired_geometry
                           else int(cursor_x + (slot_width - normal_width) / 2)),
                        y=word_y,
                        is_important=is_important,
                        expression=plan.expression_for(word_index),
                        font_role=role,
                    ),
                ))
                cursor_x += slot_width

        return positioned

    def measure_dynamic_caption(self, plan: CaptionPlan) -> tuple[int, int]:
        """Measure the stable maximum-scale box used by every word state."""
        engine = self._resolved_plan_engine(plan)
        if engine is not self:
            return engine.measure_dynamic_caption(plan)
        _lines, _font, _line_height, width, height = (
            self._dynamic_caption_geometry(plan)
        )
        return (int(round(width)), int(round(height)))

    def place_dynamic_caption(
        self,
        plan: CaptionPlan,
        *,
        name: str,
        center_x: float,
        center_y: float,
        text_alignment: str = "center",
    ) -> Placement:
        """Resolve a normalized proposal point using authoritative text size.

        This is used only by the opt-in placement engine. A proposal point is
        not a certified safe rectangle: no fitting, clamping or safety repair
        occurs here. The caller must measure the final visual bounds and check
        them before selecting the placement.
        """
        from math import isfinite

        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not isfinite(value) or not 0 <= value <= 1
               for value in (center_x, center_y)):
            raise ValueError("proposal center coordinates must be finite and in [0, 1]")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("proposal name must be a nonempty string")
        if text_alignment not in ("auto", "left", "center", "right"):
            raise ValueError("unsupported proposal text alignment")
        width, height = self.measure_dynamic_caption(plan)
        return Placement(
            name, round(self.video.width * center_x - width / 2),
            round(self.video.height * center_y - height / 2),
            width, height, text_alignment,
        )

    def _resolved_plan_engine(self, plan: CaptionPlan) -> LayoutEngine:
        """Measure and execute compiled typography with the same geometry authority."""
        if not plan.resolved_lines and not plan.resolved_word_styles:
            return self
        if (self.resolved_lines == plan.resolved_lines
                and self.resolved_word_styles == plan.resolved_word_styles):
            return self
        if plan.resolved_word_styles and len(plan.resolved_word_styles) != len(plan.caption.words):
            raise ValueError("Resolved word typography must cover every source word")
        if plan.resolved_lines:
            covered = [i for row in plan.resolved_lines for i in row.indices]
            if sorted(covered) != list(range(len(plan.caption.words))):
                raise ValueError("Resolved caption rows must cover source words exactly once")
        key = (plan.resolved_lines, plan.resolved_word_styles)
        if key not in self._caption_engines:
            self._caption_engines[key] = LayoutEngine(
                self.video, self.style, self.layout,
                composition_policy=self.composition_policy,
                resolved_lines=plan.resolved_lines, constraints=self.constraints,
                resolved_word_styles=plan.resolved_word_styles)
            self._caption_engines[key].timing_diagnostics = self.timing_diagnostics
        return self._caption_engines[key]

    def position_caption_snapshot(self, plan: CaptionPlan, placement: Placement) -> list[tuple[int, RenderedWord]]:
        """Measured static slots for authored hard-cut states, with source timing."""
        engine = self._resolved_plan_engine(plan)
        if engine is not self:
            return engine.position_caption_snapshot(plan, placement)
        if self.resolved_word_styles and len(self.resolved_word_styles) != len(plan.caption.words):
            raise ValueError("Resolved word typography must cover every source word")
        return [(i, replace(rw, scale=self._dynamic_word_max_scale(plan, i),
                            asr_start=plan.caption.words[i].raw_start, asr_end=plan.caption.words[i].raw_end,
                            raw_start=plan.caption.words[i].raw_start, raw_end=plan.caption.words[i].raw_end,
                            aligned_start=(plan.caption.words[i].aligned_start if plan.caption.words[i].aligned_start is not None else plan.caption.words[i].start),
                            aligned_end=(plan.caption.words[i].aligned_end if plan.caption.words[i].aligned_end is not None else plan.caption.words[i].end),
                            confidence=plan.caption.words[i].confidence,
                            visual_reveal_time=plan.caption.words[i].start))
                for i, rw in self._position_dynamic_caption(plan, placement)]

    def measure_final_visual_bbox(
        self,
        plan: CaptionPlan,
        placement: Placement,
        *,
        contain: bool = False,
    ) -> tuple[int, int, int, int]:
        """Compute the exact visual bounding box (left, top, right, bottom) of the positioned caption.

        Reuses the exact run measurement, slot positioning, and shadow padding
        as Renderer._render_v3 to eliminate any drift.
        Proposal validation uses raw geometry by default; ``contain=True``
        measures the geometry emitted by build_dynamic_states.
        """
        engine = self._resolved_plan_engine(plan)
        if engine is not self:
            return engine.measure_final_visual_bbox(plan, placement, contain=contain)
        positioned = self._position_dynamic_caption(plan, placement)
        if contain:
            positioned = self._contain_dynamic_caption(plan, positioned)
        if not positioned:
            return (placement.x, placement.y, placement.x + placement.width, placement.y + placement.height)
        return self._positioned_visual_bbox(plan, positioned)

    def _positioned_visual_bbox(
        self, plan: CaptionPlan, positioned: list[tuple[int, RenderedWord]],
    ) -> tuple[int, int, int, int]:
        from math import floor, ceil
        runs = []
        for word_index, rw in positioned:
            if not rw.text:
                continue
            scale = self._dynamic_word_max_scale(plan, word_index)
            run = measure_word(self.style, rw.text, rw.font_role, scale, rw.resolved_font_path)
            x = rw.x - (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
            y = rw.y
            runs.append((rw, run, x, y))
        if not runs:
            return (0, 0, 0, 0)
        ink_left = floor(min(x + r.bbox[0] for w, r, x, y in runs))
        ink_top = floor(min(y + r.bbox[1] for w, r, x, y in runs))
        ink_right = ceil(max(x + r.bbox[2] for w, r, x, y in runs))
        ink_bottom = ceil(max(y + r.bbox[3] for w, r, x, y in runs))
        pad = shadow_padding(self.style)
        offset = max(0, getattr(self.style, "shadow_offset", 0))
        return (ink_left - pad, ink_top - pad, ink_right + pad + offset, ink_bottom + pad + offset)

    def _contain_dynamic_caption(
        self, plan: CaptionPlan, positioned: list[tuple[int, RenderedWord]],
    ) -> list[tuple[int, RenderedWord]]:
        """Clamp the complete landscape render envelope once, before reveal.

        Slot widths are not ink bounds: overhang and effect padding can cross
        an edge even when the placement rectangle fits. Keep proposal measurement
        unmodified for Layer 3 validation; containment owns emitted geometry only.
        Portrait uses its established placement contract unchanged.
        """
        if is_portrait(self.video) or not self.style_behavior.is_dynamic or not positioned:
            return positioned
        from math import ceil, floor

        safe = self.constraints.safe_area
        left = ceil(max(0, self.layout.margin_x, safe.left))
        right = floor(min(self.video.width, self.video.width - self.layout.margin_x, safe.right))
        top = ceil(max(0, self.layout.margin_y, safe.top))
        bottom = floor(min(self.video.height, self.video.height - self.layout.margin_y, safe.bottom))
        x0, y0, x1, y1 = self._positioned_visual_bbox(plan, positioned)
        if x1 - x0 > right - left or y1 - y0 > bottom - top:
            raise ValueError("Caption render envelope exceeds the available safe area; fit or wrap the caption before rendering")
        dx = max(left - x0, min(0, right - x1))
        dy = max(top - y0, min(0, bottom - y1))
        return [(index, replace(word, x=word.x + dx, y=word.y + dy))
                for index, word in positioned]

    def dynamic_line_count(self, plan: CaptionPlan) -> int:
        """Return the measured line count for a dynamic caption."""
        lines, *_rest = self._dynamic_caption_geometry(plan)
        return len(lines)

    def _balanced_dynamic_lines(
        self,
        indexed_words: list[tuple[int, Word]],
        plan: CaptionPlan,
        display_tokens: list[DisplayToken],
        available_width: float,
    ) -> list[list[tuple[int, Word]]] | None:
        choices = []
        for split in range(1, len(indexed_words)):
            if not display_tokens[split].space_before:
                continue
            candidate = [indexed_words[:split], indexed_words[split:]]
            widths = [
                self._dynamic_line_width(line, plan, display_tokens)
                for line in candidate
            ]
            if max(widths) > available_width:
                continue
            ending = indexed_words[split - 1][1].text.lower().strip(",.!?")
            penalty = self.style.font_size * 2 if ending in AVOID_END_WORDS else 0
            orphan = (
                self.style.font_size
                if min(split, len(indexed_words) - split) == 1 else 0
            )
            choices.append((abs(widths[0] - widths[1]) + penalty + orphan, split))
        if not choices:
            return None
        split = min(choices)[1]
        return [indexed_words[:split], indexed_words[split:]]

    def _resolve_composition_lines(
        self,
        indexed_words: list[tuple[int, Word]],
        plan: CaptionPlan,
        display_tokens: list[DisplayToken],
        available_width: float,
        default_lines: list[list[tuple[int, Word]]],
    ) -> tuple[list[list[tuple[int, Word]]], CaptionComposition, str | None, bool]:
        policy = self.composition_policy
        assert policy is not None
        requested = policy.composition
        balanced = self._balanced_dynamic_lines(
            indexed_words, plan, display_tokens, available_width,
        )

        def fits(candidate: list[list[tuple[int, Word]]]) -> bool:
            return (
                1 <= len(candidate) <= 3
                and all(candidate)
                and all(
                    self._dynamic_line_width(line, plan, display_tokens)
                    <= available_width
                    for line in candidate
                )
            )

        def safe_fallback():
            if balanced is not None:
                return (
                    balanced,
                    CaptionComposition.TWO_LINE_BALANCED,
                    CaptionComposition.TWO_LINE_BALANCED.value,
                    True,
                )
            return (
                default_lines,
                CaptionComposition.INLINE,
                CaptionComposition.INLINE.value,
                True,
            )

        if requested == CaptionComposition.INLINE:
            return default_lines, requested, None, False

        if requested == CaptionComposition.TWO_LINE_BALANCED:
            if balanced is not None:
                return balanced, requested, None, False
            return safe_fallback()

        hero = self._hero_indices(plan)
        if not hero:
            return safe_fallback()
        start, end = hero[0], hero[-1] + 1

        if requested == CaptionComposition.HERO_SECOND_LINE:
            candidate = [indexed_words[:start], indexed_words[start:]]
            candidate = [line for line in candidate if line]
            if len(candidate) == 2 and fits(candidate):
                return candidate, requested, None, False
            return safe_fallback()

        if requested == CaptionComposition.HERO_CENTERED:
            if len(indexed_words) > 6 or len(hero) > 3:
                return safe_fallback()
            candidate = [
                indexed_words[:start],
                indexed_words[start:end],
                indexed_words[end:],
            ]
            candidate = [line for line in candidate if line]
            if len(candidate) >= 2 and fits(candidate):
                return candidate, requested, None, False
            # A two-word expressive phrase may use two centered hero lines
            # rather than shrinking or mixing primary and hero words.
            if len(hero) == 2 and not indexed_words[end:]:
                candidate = [
                    indexed_words[:start],
                    indexed_words[start:start + 1],
                    indexed_words[start + 1:end],
                ]
                candidate = [line for line in candidate if line]
                if len(candidate) <= 3 and fits(candidate):
                    return candidate, requested, None, True
            return safe_fallback()

        return safe_fallback()

    def _dynamic_caption_geometry(
        self,
        plan: CaptionPlan,
    ) -> tuple[
        list[list[tuple[int, Word]]],
        ImageFont.FreeTypeFont,
        int,
        float,
        int,
    ]:
        # V3 explicitly budgets ink and shadow inside safe margins; the legacy
        # extra 5% reserve would unnecessarily split valid two-line phrases.
        available_width = (
            self.area_width - 2 * shadow_padding(self.style)
            if self.style_behavior.is_dynamic
            else self.area_width * 0.95
        )
        indexed_words = list(enumerate(plan.caption.words))
        display_tokens = self._dynamic_display_tokens(plan)
        lines: list[list[tuple[int, Word]]] = []
        current_line: list[tuple[int, Word]] = []
        current_width = 0.0

        for word_index, word in indexed_words:
            display = display_tokens[word_index]
            text = display.text
            slot_width = self._dynamic_slot_width(
                text,
                plan,
                word_index,
            )
            needed = slot_width + (
                self._word_gap(current_line[-1][0], word_index)
                if current_line and display.space_before
                else 0.0
            )
            if (
                current_width + needed > available_width
                and current_line
                and display.space_before
            ):
                lines.append(current_line)
                current_line = [(word_index, word)]
                current_width = slot_width
            else:
                current_line.append((word_index, word))
                current_width += needed
        if current_line:
            lines.append(current_line)

        resolved_composition = None
        fallback_composition = None
        clipping_prevention_triggered = False
        if self.resolved_lines:
            lines = [[indexed_words[i] for i in line.indices] for line in self.resolved_lines]
        elif self.composition_policy is not None:
            (
                lines,
                resolved_composition,
                fallback_composition,
                clipping_prevention_triggered,
            ) = self._resolve_composition_lines(
                indexed_words,
                plan,
                display_tokens,
                available_width,
                lines,
            )
        elif plan.treatment_plan is not None and plan.treatment_plan.composition is not None and self._is_creative_engine:
            comp = plan.treatment_plan.composition
            if comp == CaptionComposition.HERO_SECOND_LINE and plan.treatment_plan.emphasis_span:
                split = plan.treatment_plan.emphasis_span[0]
                if 0 < split < len(indexed_words) and display_tokens[split].space_before:
                    candidate = [indexed_words[:split], indexed_words[split:]]
                    widths = [self._dynamic_line_width(line, plan, display_tokens) for line in candidate]
                    if max(widths) <= available_width:
                        lines = candidate
            elif comp == CaptionComposition.TWO_LINE_BALANCED:
                balanced = self._balanced_dynamic_lines(indexed_words, plan, display_tokens, available_width)
                if balanced is not None:
                    lines = balanced
        elif self.style_behavior.paired_geometry and len(lines) == 2:
            # Keep the measured line count but balance legal phrase boundaries.
            choices = []
            for split in range(1, len(indexed_words)):
                if not display_tokens[split].space_before:
                    continue
                candidate = [indexed_words[:split], indexed_words[split:]]
                widths = [self._dynamic_line_width(line, plan, display_tokens)
                          for line in candidate]
                if max(widths) > available_width:
                    continue
                ending = indexed_words[split - 1][1].text.lower().strip(",.!?")
                penalty = (self.style.font_size * 2 if ending in AVOID_END_WORDS else 0)
                orphan = self.style.font_size if min(split, len(indexed_words) - split) == 1 else 0
                choices.append((abs(widths[0] - widths[1]) + penalty + orphan, split))
            if choices:
                split = min(choices)[1]
                lines = [indexed_words[:split], indexed_words[split:]]

        reserve_scale = max(
            (
                self._dynamic_word_max_scale(plan, word_index)
                for word_index, _word in indexed_words
            ),
            default=1.0,
        )
        reserve_font = self._dynamic_font(reserve_scale)
        reserve_bbox = reserve_font.getbbox("Ayg|")
        line_spacing = 1.25 if is_portrait(self.video) else 1.35
        line_height = int((reserve_bbox[3] - reserve_bbox[1]) * line_spacing)
        offset_room = abs(int(self.style.font_size * plan.style.active_y_offset_frac))
        line_height += offset_room
        block_height = len(lines) * line_height
        if self.style_behavior.is_dynamic:
            top, bottom, padding = self._v3_vertical_bounds(plan)
            ink_height = bottom - top
            line_gap_multiplier = (
                self.composition_policy.line_gap_multiplier
                if self.composition_policy is not None else 1.0
            )
            line_height = ink_height + max(1, round(
                self.style.font_size
                * DYNAMIC_STYLE_DEFAULTS.line_gap_frac
                * line_gap_multiplier
            ))
            block_height = ink_height + (len(lines) - 1) * line_height + 2 * padding
            if self.resolved_lines:
                _offsets, block_height = self._resolved_row_geometry(plan, lines)
        elif self.style_behavior.is_polished:
            top, bottom, padding = self._v2_vertical_bounds(plan)
            ink_height = bottom - top
            line_height = ink_height + max(1, round(self.style.font_size * POLISHED_STYLE_DEFAULTS.line_gap_frac))
            block_height = ink_height + (len(lines) - 1) * line_height + 2 * padding
        line_widths = [
            self._resolved_row_width(row_index, line, plan, display_tokens)
            for row_index, line in enumerate(lines)
        ]
        block_width = max(line_widths, default=1.0)
        if self.resolved_lines:
            block_width = max(block_width, max((min(available_width, self.constraints.safe_area.width - 2*shadow_padding(self.style))
                              * row.divider_width_ratio for row in self.resolved_lines if row.divider_after), default=0.))
        if self.style_behavior.is_dynamic:
            block_width += 2 * shadow_padding(self.style)
        if self.composition_policy is not None and resolved_composition is not None:
            block_left = self.area_x_start + (self.area_width - block_width) / 2
            block_top = self._fixed_block_top(block_height)

            def line_text(line):
                parts = []
                for offset, (word_index, _word) in enumerate(line):
                    token = display_tokens[word_index]
                    if offset > 0 and token.space_before:
                        parts.append(" ")
                    parts.append(token.text)
                return "".join(parts)

            hero = self._hero_indices(plan)
            self.composition_diagnostics[id(plan)] = CompositionDiagnostics(
                requested_policy=self.composition_policy.composition.value,
                resolved_policy=resolved_composition.value,
                resolved_lines=tuple(line_text(line) for line in lines),
                hero_span=hero,
                hero_text=" ".join(
                    display_tokens[index].text for index in hero
                ),
                hero_only_casing=(
                    self.composition_policy.hero_uppercase
                    and not self.style.uppercase
                ),
                measured_line_widths=tuple(round(width, 2) for width in line_widths),
                layout_bbox=(
                    round(block_left),
                    round(block_top),
                    round(block_left + block_width),
                    round(block_top + block_height),
                ),
                fallback_composition=fallback_composition,
                clipping_prevention_triggered=clipping_prevention_triggered,
            )
        return lines, reserve_font, line_height, block_width, block_height

    def _resolved_row_geometry(self, plan, lines):
        """Compact measured row baselines for unequal support/display roles.

        A hero's height must not become every support row's line height. This
        same ink calculation is used by both candidate measurement and emission.
        """
        tokens = self._dynamic_display_tokens(plan)
        padding = shadow_padding(self.style)
        cursor = padding
        offsets = []
        line_box = self.composition_policy.line_box_em if self.composition_policy else None
        row_boxes = [row.line_box_em for row in self.resolved_lines[:len(lines)]]
        if line_box is not None or (row_boxes and all(row_boxes)):
            # Baseline sits the line box's ascent below its top; glyph ink may
            # overflow the box exactly as it does in CSS.
            for row_index, line in enumerate(lines):
                ascent, descent = (row_boxes[row_index] if row_boxes else None) or line_box
                size = self.style.font_size * max(self._dynamic_word_max_scale(plan, i) for i, _word in line)
                offsets.append(round(cursor + ascent * size))
                cursor += (ascent + descent) * size
                if row_index < len(lines) - 1 and row_index < len(self.resolved_lines):
                    # CSS margin between line boxes, in em of the base size.
                    cursor += self.resolved_lines[row_index].gap_after_em * self.style.font_size
            return offsets, ceil(cursor + padding)
        multiplier = self.composition_policy.line_gap_multiplier if self.composition_policy else 1.
        gap = max(1, round(self.style.font_size * DYNAMIC_STYLE_DEFAULTS.line_gap_frac * multiplier))
        for row_index, line in enumerate(lines):
            bounds = [measure_word(self.style, tokens[i].text, self._font_role(plan, i),
                      self._dynamic_word_max_scale(plan, i), self._resolved_path(plan, i)).bbox
                      for i, _word in line]
            top = floor(min(b[1] for b in bounds))
            bottom = ceil(max(b[3] for b in bounds))
            offsets.append(cursor-top)
            row_gap = max(gap, round(self.style.font_size * self.resolved_lines[row_index].gap_after_em))
            cursor += bottom-top + (row_gap if row_index < len(lines)-1 else 0)
        return offsets, cursor+padding

    def _dynamic_slot_width(
        self,
        text: str,
        plan: CaptionPlan,
        word_index: int,
    ) -> float:
        role = self._font_role(plan, word_index)
        if self.style_behavior.is_dynamic:
            return measure_word(self.style, text, role, self._dynamic_word_max_scale(plan, word_index),
                                self._resolved_path(plan, word_index)).width
        base_font = self.editorial_font if role == FontRole.HIGHLIGHT else self.font
        max_scale = self._dynamic_word_max_scale(plan, word_index)
        scaled_font = self._dynamic_font(max_scale, font_role=role)
        if self.style_behavior.is_polished:
            bbox = scaled_font.getbbox(text, anchor="ls")
            return max(scaled_font.getlength(text), bbox[2] - bbox[0])
        return max(
            base_font.getlength(text),
            scaled_font.getlength(text),
        )

    def _word_gap(self, previous_index: int, word_index: int) -> float:
        """Space between two adjacent words: the line's word space unless either
        word sets its own (``ResolvedWordStyle.space_em``; the wider one wins)."""
        own = [self.resolved_word_styles[i].space_em for i in (previous_index, word_index)
               if self.resolved_word_styles and self.resolved_word_styles[i].space_em is not None]
        return max(own) * self.style.font_size if own else self.space_width

    def _dynamic_word_max_scale(
        self,
        plan: CaptionPlan,
        word_index: int,
    ) -> float:
        if self.resolved_word_styles:
            return self.resolved_word_styles[word_index].scale
        line = self._resolved_line(word_index)
        if line is not None:
            return line.keyword_scale if word_index in self._hero_indices(plan) else line.primary_scale
        if self.style_behavior.is_dynamic:
            role = self._font_role(plan, word_index)
            if role is FontRole.HIGHLIGHT:
                return self.style.editorial_scale
            if role is FontRole.NUMERIC:
                return min(self.style.editorial_scale, self.style.normal_scale * 1.15)
            if bool(self.style.creative_accent_roles) and (
                word_index == 0
                or word_index in plan.keyword_indices
                or any(word_index in span for span in plan.keyword_spans)
                or (word_index < len(plan.semantic_font_roles) and plan.semantic_font_roles[word_index] in (
                    SemanticFontRole.KEYWORD, SemanticFontRole.NUMERIC
                ))
                or plan.expression_for(word_index) is not ExpressionType.NONE
            ):
                return min(self.style.editorial_scale, self.style.normal_scale * 1.25)
            return self.style.normal_scale
        if self.style_behavior.is_editorial or self.style_behavior.is_polished:
            role = self._font_role(plan, word_index)
            base_scale = (
                self.style.editorial_scale
                if role == FontRole.HIGHLIGHT
                else (self.style.normal_scale if self.style_behavior.is_polished else 1.0)
            )
            delta = self.style.active_scale_delta
            if self.style_behavior.is_polished:
                word = plan.caption.words[word_index]
                boundary = (plan.caption.words[word_index + 1].start
                            if word_index + 1 < len(plan.caption.words) else word.end)
                if not self.style.enable_animation or boundary - word.start < 0.10:
                    delta = 0.0
            return base_scale + delta

        expression = plan.expression_for(word_index)
        legacy_keyword = (
            word_index in plan.keyword_indices
            and expression is ExpressionType.NONE
        )
        return max(
            resolve_word_scale(
                plan.style,
                plan.tone,
                expression,
                is_active=False,
                legacy_keyword=legacy_keyword,
            ),
            resolve_word_scale(
                plan.style,
                plan.tone,
                expression,
                is_active=True,
                legacy_keyword=legacy_keyword,
            ),
        )

    def _v2_vertical_bounds(self, plan: CaptionPlan) -> tuple[int, int, int]:
        bounds = [self._dynamic_font(self.style.normal_scale).getbbox("Ayg|", anchor="ls")]
        for index, token in enumerate(self._dynamic_display_tokens(plan)):
            font = self._dynamic_font(self._dynamic_word_max_scale(plan, index),
                                      self._font_role(plan, index))
            bounds.append(font.getbbox(token.text, anchor="ls"))
        padding = self.style.outline_width + self.style.shadow_offset + int(self.style.shadow_blur * 3) + 1
        return min(b[1] for b in bounds), max(b[3] for b in bounds), padding

    def _dynamic_font(
        self,
        scale: float,
        font_role: FontRole = FontRole.PRIMARY,
    ) -> ImageFont.FreeTypeFont:
        size = max(1, int(round(self.style.font_size * scale)))
        if font_role == FontRole.HIGHLIGHT and self.style.editorial_font_path:
            if size not in self._dynamic_editorial_fonts:
                try:
                    self._dynamic_editorial_fonts[size] = ImageFont.truetype(
                        self.style.editorial_font_path,
                        size,
                    )
                except Exception:
                    if self.style.font_pair is not None:
                        raise
                    return self._dynamic_font(scale, FontRole.PRIMARY)
            return self._dynamic_editorial_fonts[size]

        if font_role == FontRole.NUMERIC and getattr(self.style, "numeric_font_path", ""):
            if size not in self._dynamic_numeric_fonts:
                try:
                    self._dynamic_numeric_fonts[size] = ImageFont.truetype(
                        self.style.numeric_font_path,
                        size,
                    )
                except Exception:
                    return self._dynamic_font(scale, FontRole.PRIMARY)
            return self._dynamic_numeric_fonts[size]

        if size not in self._dynamic_fonts:
            self._dynamic_fonts[size] = ImageFont.truetype(
                self.style.font_path,
                size,
            )
        return self._dynamic_fonts[size]

    def _dynamic_display_tokens(self, plan: CaptionPlan) -> list[DisplayToken]:
        tokens = format_display_tokens(
            [word.text for word in plan.caption.words],
            uppercase=self.style.uppercase,
        )
        if (
            self.composition_policy is not None
            and self.composition_policy.hero_uppercase
            and not self.style.uppercase
        ):
            hero_indices = set(self._hero_indices(plan))
            tokens = [
                replace(token, text=token.text.upper())
                if index in hero_indices else token
                for index, token in enumerate(tokens)
            ]
        if self.resolved_word_styles:
            from .._3_creative.typography.display_text import lowercase_display_text
            tokens = [replace(token, text=token.text.upper()) if self.resolved_word_styles[i].uppercase
                      else replace(token, text=lowercase_display_text(token.text)) if self.resolved_word_styles[i].lowercase
                      else token for i, token in enumerate(tokens)]
        # Script Typography Contract: script fonts preserve natural casing rather than forcing ALL CAPS
        from .._3_creative.typography.typography import is_script_font
        highlight_font = getattr(self.style, "hero_font", "") or getattr(getattr(self.style, "font_pair", None), "highlight_font", "")
        if is_script_font(highlight_font) or is_script_font(getattr(self.style, "editorial_font_path", "")):
            from .._3_creative.typography.display_text import _clean_token_text
            for index, word in enumerate(plan.caption.words):
                if index < len(tokens) and self._font_role(plan, index) == FontRole.HIGHLIGHT:
                    tokens[index] = replace(tokens[index], text=_clean_token_text(word.text))
        if self.style.smart_punctuation:
            from .._3_creative.typography.display_text import smart_punctuation
            tokens = [replace(token, text=smart_punctuation(token.text)) for token in tokens]
        if self.style.remove_trailing_punctuation:
            from .._3_creative.typography.display_text import remove_trailing_punctuation
            tokens = [replace(token, text=remove_trailing_punctuation(token.text)) for token in tokens]
        return tokens

    def _resolved_row_width(self, row_index, line, plan, display_tokens) -> float:
        """Row width; a justified row is its words alone (gaps absorb the rest)."""
        if self.resolved_lines and self.resolved_lines[row_index].alignment == "justify":
            return sum(self._dynamic_slot_width(display_tokens[i].text, plan, i) for i, _word in line)
        indent = (self.resolved_lines[row_index].indent_em * self.style.font_size
                  if self.resolved_lines and self.resolved_lines[row_index].alignment == "left" else 0.)
        return indent + self._dynamic_line_width(line, plan, display_tokens)

    def _dynamic_line_width(
        self,
        line: list[tuple[int, Word]],
        plan: CaptionPlan,
        display_tokens: list[DisplayToken],
    ) -> float:
        width = 0.0
        for offset, (word_index, _word) in enumerate(line):
            display = display_tokens[word_index]
            if offset > 0 and display.space_before:
                width += self._word_gap(line[offset - 1][0], word_index)
            width += self._dynamic_slot_width(
                display.text,
                plan,
                word_index,
            )
        return width

    # ------------------------------------------------------------------
    # Positioning
    # ------------------------------------------------------------------

    def _fixed_block_top(self, block_height: float) -> float:
        """Resolve a fixed vertical block position using the configured anchor."""
        if self.layout.position == "top":
            block_top = self.layout.margin_y
        elif self.layout.position == "bottom":
            block_top = self.video.height - self.layout.margin_y - block_height
        else:
            block_top = self.anchor_y - block_height // 2

        if self.layout.position == BOTTOM_CENTER_SAFE:
            safe_bottom = self.video.height - self.layout.margin_y
            block_top = min(block_top, safe_bottom - block_height)
        return max(0, min(block_top, self.video.height - block_height))

    def _position_lines(
        self,
        lines: list[Line],
        highlight_word_index: int | None = None,
        total_lines_hint: int | None = None,
    ) -> list[RenderedWord]:
        """Compute pixel (x, y) for every word across multiple lines.

        The text block is vertically centred on ``self.anchor_y``.
        Each line is horizontally centred within the subtitle area.
        ``total_lines_hint`` reserves vertical space for future lines
        in karaoke mode so text doesn't jump around as lines are added.
        """
        line_height = self._line_height()
        display_lines = total_lines_hint if total_lines_hint else len(lines)
        block_height = display_lines * line_height
        block_top = self._fixed_block_top(block_height)

        rendered: list[RenderedWord] = []
        global_word_idx = 0

        for line_idx, line in enumerate(lines):
            line_width = sum(self._word_slot_width(w.text) for w in line.words)
            line_width += self.space_width * max(0, len(line.words) - 1)
            line_x = self.area_x_start + int((self.area_width - line_width) / 2)
            line_y = (
                block_top
                + line_idx * line_height
                + self._highlight_vertical_padding()
            )

            cursor_x = line_x
            for w in line.words:
                normal_width = self.font.getlength(w.text)
                slot_width = self._word_slot_width(w.text)
                is_current = (
                    highlight_word_index is not None
                    and global_word_idx == highlight_word_index
                )
                rendered.append(RenderedWord(
                    text=w.text,
                    x=int(cursor_x + (slot_width - normal_width) / 2),
                    y=int(line_y),
                    is_current=is_current,
                ))
                cursor_x += slot_width + self.space_width
                global_word_idx += 1

        return rendered

    def _center_single_word(self, text: str) -> RenderedWord:
        """Position a single word at the centre of the subtitle anchor."""
        word_width = self.font.getlength(text)
        bbox = self.font.getbbox(text)
        highlight_bbox = self.highlight_font.getbbox(text)
        word_height = max(
            bbox[3] - bbox[1],
            highlight_bbox[3] - highlight_bbox[1],
        )
        vertical_padding = self._highlight_vertical_padding()

        x = self.area_x_start + int((self.area_width - word_width) / 2)
        y = self._fixed_block_top(word_height) + vertical_padding
        y = max(
            vertical_padding,
            min(y, self.video.height - word_height + vertical_padding),
        )

        return RenderedWord(text=text, x=x, y=y, is_current=True)

    def _line_height(self) -> int:
        """Compute line height from font metrics with comfortable spacing."""
        normal_bbox = self.font.getbbox("Ayg|")
        highlight_bbox = self.highlight_font.getbbox("Ayg|")
        raw_height = max(
            normal_bbox[3] - normal_bbox[1],
            highlight_bbox[3] - highlight_bbox[1],
        )
        return int(raw_height * 1.35)

    def _word_slot_width(self, text: str) -> float:
        """Reserve enough horizontal room for the word's highlighted size."""
        return max(
            self.font.getlength(text),
            self.highlight_font.getlength(text),
        )

    def _highlight_vertical_padding(self) -> int:
        normal_asc, normal_desc = self.font.getmetrics()
        highlight_asc, highlight_desc = self.highlight_font.getmetrics()
        return max(
            0,
            ((highlight_asc + highlight_desc) - (normal_asc + normal_desc)) // 2,
        )

def fit_caption_font_size(
    video: VideoInfo,
    style: StyleConfig,
    layout: LayoutConfig,
    plan: CaptionPlan,
    *,
    min_font_size: int | None = None,
    max_font_size: int | None = None,
    composition_policy: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    """Deterministic fit-to-layout: measures actual text with actual font and fits available geometry.

    Layer 3 produces preferred size, bounds, and roles.
    Layer 4 owns exact measurement, reducing size within allowed bounds if text overflows
    line limits or available width, or scaling up bounded punchy short captions.
    """
    preferred_size = style.font_size
    min_size = min_font_size if min_font_size is not None else max(14, int(round(preferred_size * 0.75)))
    max_size = max_font_size if max_font_size is not None else int(round(preferred_size * 1.15))

    current_size = preferred_size
    diagnostics = {
        "preferred_font_size": preferred_size,
        "min_font_size": min_size,
        "max_font_size": max_size,
        "final_font_size": preferred_size,
        "fit_scale_ratio": 1.0,
        "overflow_reduced": False,
        "lines_count": 1,
    }

    # Deterministic step-down iteration
    for _ in range(16):
        test_style = replace(style, font_size=current_size)
        engine = LayoutEngine(
            video,
            test_style,
            layout,
            composition_policy=composition_policy,
        )
        lines, _, _, width, height = engine._dynamic_caption_geometry(plan)
        available_width = (
            engine.area_width - 2 * shadow_padding(test_style)
            if engine.style_behavior.is_dynamic
            else engine.area_width * 0.95
        )
        available_height = video.height - 2 * layout.margin_y

        overflow_lines = len(lines) > layout.max_lines
        overflow_width = width > available_width
        overflow_height = height > available_height

        if not (overflow_lines or overflow_width or overflow_height) or current_size <= min_size:
            diagnostics["final_font_size"] = current_size
            diagnostics["fit_scale_ratio"] = round(current_size / preferred_size, 3)
            diagnostics["lines_count"] = len(lines)
            diagnostics["overflow_reduced"] = current_size < preferred_size
            return current_size, diagnostics

        # Deterministic reduction step
        reduction = min(available_width / max(1.0, width), 0.92)
        next_size = max(min_size, int(round(current_size * reduction)))
        if next_size >= current_size:
            next_size = current_size - 2
        current_size = max(min_size, next_size)

    diagnostics["final_font_size"] = current_size
    diagnostics["fit_scale_ratio"] = round(current_size / preferred_size, 3)
    diagnostics["overflow_reduced"] = current_size < preferred_size
    return current_size, diagnostics


def approve_execution_geometry(states, plans, video, style, layout, *, fit_rest_only=False):
    """Final Layer 4 measurement after late typography/weight decisions.

    Layout states before this gate are provisional. One caption receives one
    shared fit/translation across its full animated footprint, preserving anchor
    stability. No placement candidate selection or creative decisions occur here.
    ``fit_rest_only`` measures only fully opaque (rest) states, so an entrance
    that travels in from beyond the safe area is clipped by the frame, as in
    CSS, instead of shrinking the settled caption.
    """
    from math import ceil, floor
    from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_state_bounds
    engine = LayoutEngine(video, style, layout)
    safe = engine.constraints.safe_area
    left = ceil(max(0, layout.margin_x, safe.left))
    top = ceil(max(0, layout.margin_y, safe.top))
    right = floor(min(video.width, video.width - layout.margin_x, safe.right))
    bottom = floor(min(video.height, video.height - layout.margin_y, safe.bottom))
    result = list(states)
    groups = {}
    for index, state in enumerate(result):
        if not state.rendered_words:
            continue
        onset = min(word.raw_start for word in state.rendered_words)
        caption_index = next((i for i, plan in enumerate(plans)
                              if plan.caption.start - .001 <= onset <= plan.caption.end + .001), index)
        groups.setdefault(caption_index, []).append(index)
    records = []
    for caption_index, indices in groups.items():
        factor = 1.0
        measured = indices
        if fit_rest_only:
            measured = [i for i in indices
                        if all(word.opacity >= 1 for word in result[i].rendered_words)] or indices
        for attempt in range(4):
            bounds = [b for b in (measure_rendered_state_bounds(style, result[i]) for i in measured)
                      if b is not None]
            x0, y0 = min(b[0] for b in bounds), min(b[1] for b in bounds)
            x1, y1 = max(b[2] for b in bounds), max(b[3] for b in bounds)
            if x1 - x0 <= right - left and y1 - y0 <= bottom - top:
                break
            if attempt == 3 or right <= left or bottom <= top:
                raise ValueError("Final caption glyph footprint cannot fit inside the configured safe area")
            shrink = min((right - left) / max(1, x1 - x0),
                         (bottom - top) / max(1, y1 - y0)) * .98
            factor *= shrink
            for i in indices:
                result[i] = replace(result[i], rendered_words=[replace(word,
                    scale=word.scale * shrink,
                    x=round(x0 + (word.x - x0) * shrink),
                    y=round(y0 + (word.y - y0) * shrink)) for word in result[i].rendered_words],
                    decoration_lines=tuple(replace(line,
                        x1=round(x0+(line.x1-x0)*shrink), x2=round(x0+(line.x2-x0)*shrink),
                        y=round(y0+(line.y-y0)*shrink), thickness=max(1,round(line.thickness*shrink)))
                        for line in result[i].decoration_lines))
        dx = max(left - x0, min(0, right - x1))
        dy = max(top - y0, min(0, bottom - y1))
        if dx or dy:
            for i in indices:
                result[i] = replace(result[i], rendered_words=[replace(word, x=word.x + dx, y=word.y + dy)
                                                              for word in result[i].rendered_words],
                    decoration_lines=tuple(replace(line, x1=line.x1+dx, x2=line.x2+dx, y=line.y+dy)
                                           for line in result[i].decoration_lines))
        records.append(dict(caption_index=caption_index, scale=factor, dx=dx, dy=dy))
    return result, records
