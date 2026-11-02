"""Timed subtitle-state construction owned by ``LayoutEngine``."""

from __future__ import annotations

from dataclasses import replace
from math import ceil
from magic_hour_subtitles.core.models import CaptionPlan, ExpressionType, FontRole, Line, Page, PlacementPlan, RenderedWord, SubtitleState, Word, WordTimingDiagnostic
from .._3_creative.style.renderer_style_defaults import DYNAMIC_STYLE_DEFAULTS
from .._3_creative.motion.motion_style_plan import css_ease
from .caption_geometry import resolve_word_scale


MIN_DYNAMIC_STATE_DURATION = 0.10


class CaptionStateBuilder:
    """Timed ``SubtitleState`` construction for ``LayoutEngine``.

    Word reveal intervals, karaoke/word/chunk pagination and timing
    diagnostics; composed into ``LayoutEngine`` with ``CaptionGeometry``.
    """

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
                    # Reuse ordinary approved slots and dynamic opacity execution;
                    # displaying a phrase never changes its source word timings.
                    block_states, _, _ = engine._dynamic_word_states(
                        plan, positioned, len(words)-1,
                        calibrated_intervals[0][1], caption_end_bound,
                        caption_entrance=True, motion_plan=engine_motion_plan)
                    states.extend(block_states)
                    state_plans.extend([plan] * len(block_states))
                    continue
                for active_index, c_start, c_end, aligned_s, prev_e, gap, _offset, clamped, clamp_reason in calibrated_intervals:
                    actual_visual_start = c_start
                    word_states, anim_dur, anim_status = engine._dynamic_word_states(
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
                    states.extend(engine._polished_word_states(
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

    def _polished_word_states(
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
            actual = max(min_allowed, actual)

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

    def _dynamic_word_states(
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

    def _build_word(self, words: list[Word]) -> list[SubtitleState]:
        states: list[SubtitleState] = []
        for w in words:
            rw = self._center_single_word(w.text)
            states.append(SubtitleState(
                rendered_words=[rw], start=w.start, end=w.end,
            ))
        return states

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
