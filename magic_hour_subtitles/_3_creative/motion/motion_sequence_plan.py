"""Layer 3 Motion Sequence Planning and Temporal Coherence V1.

Provides sequence-level motion planning across temporal sequences of CaptionPlans,
preventing mechanical repetition and smoothing phrasing transitions without altering
canonical speech timestamps, placement, or typography.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any, Sequence

from magic_hour_subtitles.core.models import CaptionPlan, StyleConfig
from .motion_style_plan import (
    MotionStylePlan,
    resolve_motion_style_plan,
)

MOTION_SEQUENCE_PLAN_SCHEMA_VERSION = "motion-sequence-plan.v1"


@dataclass(frozen=True)
class MotionTransition:
    """Audit trail for the transition between caption i-1 and caption i."""

    caption_index: int
    gap_ms: float
    transition_kind: str  # "initial", "continuation", "normal", "cadence", "contrast:energy_rise", "contrast:energy_release", "contrast:transition", "reset:pause", "reset:cut"
    is_reset: bool
    run_length: int
    enter_multiplier: float
    reveal_multiplier: float
    settle_multiplier: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MotionSequencePlan:
    """Immutable Layer 3 sequence motion specification.

    Contains the resolved MotionStylePlans for all captions and their transition records.
    """

    schema_version: str
    plans: tuple[MotionStylePlan, ...]
    transitions: tuple[MotionTransition, ...]
    video_caption_count: int
    reset_count: int
    continuation_count: int
    cadence_count: int
    contrast_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "video_caption_count": self.video_caption_count,
            "reset_count": self.reset_count,
            "continuation_count": self.continuation_count,
            "cadence_count": self.cadence_count,
            "contrast_count": self.contrast_count,
            "transitions": [t.to_dict() for t in self.transitions],
            "plans": [p.to_dict() for p in self.plans],
        }


def resolve_motion_sequence_plan(
    plans: Sequence[CaptionPlan],
    style: StyleConfig,
    *,
    is_creative_engine: bool | None = None,
    cut_timestamps: Sequence[float] = (),
) -> MotionSequencePlan:
    """Resolve explicit MotionSequencePlan across an ordered sequence of CaptionPlans.

    Evaluates temporal gaps, scene cut boundaries, semantic profile continuity,
    and profile contrast to apply gentle, bounded (±3-5%) rhythm modulations.
    Never recursively compounds multipliers: every adjustment anchors to the caption's
    independent semantic/prosodic baseline.
    """
    if not plans:
        return MotionSequencePlan(
            schema_version=MOTION_SEQUENCE_PLAN_SCHEMA_VERSION,
            plans=(),
            transitions=(),
            video_caption_count=0,
            reset_count=0,
            continuation_count=0,
            cadence_count=0,
            contrast_count=0,
        )

    # Clean and sort cut timestamps
    cuts = tuple(sorted(set(float(t) for t in cut_timestamps if t is not None)))

    resolved_motion_plans: list[MotionStylePlan] = []
    transitions: list[MotionTransition] = []

    reset_count = 0
    continuation_count = 0
    cadence_count = 0
    contrast_count = 0

    current_profile_run_length = 0

    for i, plan in enumerate(plans):
        curr_words = plan.caption.words
        if not curr_words:
            # Degraded/empty caption plan
            mp = resolve_motion_style_plan(plan, style, is_creative_engine=is_creative_engine)
            resolved_motion_plans.append(mp)
            tr = MotionTransition(
                caption_index=i,
                gap_ms=0.0,
                transition_kind="empty",
                is_reset=True,
                run_length=1,
                enter_multiplier=1.0,
                reveal_multiplier=1.0,
                settle_multiplier=1.0,
                reasons=("seq:empty",),
            )
            transitions.append(tr)
            reset_count += 1
            current_profile_run_length = 1
            continue

        if i == 0:
            is_reset = True
            transition_kind = "initial"
            gap_ms = 0.0
            run_length = 1
            enter_mult = 1.0
            reveal_mult = 1.0
            settle_mult = 1.0
            reasons = ("seq:initial",)
            reset_count += 1
            current_profile_run_length = 1
        else:
            prev_plan = plans[i - 1]
            prev_words = prev_plan.caption.words
            prev_end = prev_words[-1].end if prev_words else prev_plan.caption.end
            curr_start = curr_words[0].start if curr_words else plan.caption.start
            raw_gap = curr_start - prev_end
            gap_ms = round(max(0.0, raw_gap * 1000.0), 2)

            # 1. Reset check: Scene cut boundary between captions
            cut_occurred = any(prev_end - 1e-3 <= t <= curr_start + 1e-3 for t in cuts)

            # 2. Reset check: Long speech pause (>= 800ms)
            is_long_pause = raw_gap >= 0.80

            prev_tp = getattr(prev_plan, "treatment_plan", None)
            curr_tp = getattr(plan, "treatment_plan", None)
            prev_prof = getattr(prev_tp, "animation_profile", None) if prev_tp else None
            curr_prof = getattr(curr_tp, "animation_profile", None) if curr_tp else None
            prev_prof_str = getattr(prev_prof, "value", str(prev_prof)) if prev_prof else "none"
            curr_prof_str = getattr(curr_prof, "value", str(curr_prof)) if curr_prof else "none"

            if cut_occurred:
                is_reset = True
                transition_kind = "reset:cut"
                run_length = 1
                enter_mult = 1.0
                reveal_mult = 1.0
                settle_mult = 1.0
                reasons = ("seq:reset:cut",)
                reset_count += 1
                current_profile_run_length = 1
            elif is_long_pause:
                is_reset = True
                transition_kind = "reset:pause"
                run_length = 1
                enter_mult = 1.0
                reveal_mult = 1.0
                settle_mult = 1.0
                reasons = (f"seq:reset:pause_gap={gap_ms:.0f}ms",)
                reset_count += 1
                current_profile_run_length = 1
            elif raw_gap < 0.20:
                # 3. Continuation: Continuous phrasing (< 200ms gap)
                is_reset = False
                continuation_count += 1
                run_length = (current_profile_run_length + 1) if (prev_prof_str == curr_prof_str) else 1
                current_profile_run_length = run_length
                # Crisp entrance to avoid heavy re-announcement of continuous thought
                enter_mult = 0.96
                reveal_mult = 0.98
                settle_mult = 1.02
                transition_kind = "continuation"
                reasons = ("seq:continuation", f"seq:gap={gap_ms:.0f}ms")
            elif prev_prof_str != curr_prof_str:
                # 4. Contrast: Profile transition (200ms <= gap < 800ms)
                is_reset = False
                contrast_count += 1
                run_length = 1
                current_profile_run_length = 1

                if prev_prof_str in ("calm_reveal", "soft_editorial", "none") and curr_prof_str in ("impact", "tech_spec"):
                    enter_mult = 0.95
                    reveal_mult = 0.98
                    settle_mult = 1.04
                    transition_kind = "contrast:energy_rise"
                    reasons = ("seq:contrast:energy_rise", f"seq:{prev_prof_str}->{curr_prof_str}")
                elif prev_prof_str in ("impact", "tech_spec") and curr_prof_str in ("emotional_land", "soft_editorial", "calm_reveal"):
                    enter_mult = 1.04
                    reveal_mult = 1.02
                    settle_mult = 0.96
                    transition_kind = "contrast:energy_release"
                    reasons = ("seq:contrast:energy_release", f"seq:{prev_prof_str}->{curr_prof_str}")
                else:
                    enter_mult = 1.0
                    reveal_mult = 1.0
                    settle_mult = 1.0
                    transition_kind = "contrast:transition"
                    reasons = ("seq:contrast:transition", f"seq:{prev_prof_str}->{curr_prof_str}")
            elif prev_prof_str == curr_prof_str:
                # 5. Cadence: Profile continuity & Repetition mitigation (200ms <= gap < 800ms)
                is_reset = False
                run_length = current_profile_run_length + 1
                current_profile_run_length = run_length
                cadence_count += 1

                k = run_length - 1
                d_enter = round(0.03 * math.sin(k * math.pi / 2.0), 4)
                d_reveal = round(0.02 * math.sin(k * math.pi / 2.0), 4)
                d_settle = round(-0.02 * math.sin(k * math.pi / 2.0), 4)

                enter_mult = round(1.0 + d_enter, 4)
                reveal_mult = round(1.0 + d_reveal, 4)
                settle_mult = round(1.0 + d_settle, 4)
                transition_kind = "cadence"
                reasons = (f"seq:cadence_run={run_length}", f"seq:enter_delta={d_enter:+.3f}")
            else:
                # 6. Normal conversational transition
                is_reset = False
                run_length = 1
                current_profile_run_length = 1
                enter_mult = 1.0
                reveal_mult = 1.0
                settle_mult = 1.0
                transition_kind = "normal"
                reasons = ("seq:normal",)

        motion_plan = resolve_motion_style_plan(
            plan,
            style,
            is_creative_engine=is_creative_engine,
            sequence_enter_multiplier=enter_mult,
            sequence_reveal_multiplier=reveal_mult,
            sequence_settle_multiplier=settle_mult,
            sequence_transition_kind=transition_kind,
            sequence_run_length=run_length,
            sequence_gap_ms=gap_ms,
            sequence_reasons=reasons,
        )
        resolved_motion_plans.append(motion_plan)

        transitions.append(
            MotionTransition(
                caption_index=i,
                gap_ms=gap_ms,
                transition_kind=transition_kind,
                is_reset=is_reset,
                run_length=run_length,
                enter_multiplier=enter_mult,
                reveal_multiplier=reveal_mult,
                settle_multiplier=settle_mult,
                reasons=reasons,
            )
        )

    return MotionSequencePlan(
        schema_version=MOTION_SEQUENCE_PLAN_SCHEMA_VERSION,
        plans=tuple(resolved_motion_plans),
        transitions=tuple(transitions),
        video_caption_count=len(plans),
        reset_count=reset_count,
        continuation_count=continuation_count,
        cadence_count=cadence_count,
        contrast_count=contrast_count,
    )


def plan_motion_sequence(
    plans: Sequence[CaptionPlan],
    style: StyleConfig,
    *,
    is_creative_engine: bool | None = None,
    cut_timestamps: Sequence[float] = (),
) -> list[CaptionPlan]:
    """Resolve an entire sequence of CaptionPlans with sequence-coherent MotionStylePlans.

    Returns a new list of CaptionPlans where each plan's `motion_style_plan`
    holds the resolved sequence-coherent MotionStylePlan.
    Original CaptionPlans are NOT mutated.
    """
    seq_plan = resolve_motion_sequence_plan(
        plans,
        style,
        is_creative_engine=is_creative_engine,
        cut_timestamps=cut_timestamps,
    )
    return [
        replace(plan, motion_style_plan=motion_plan)
        for plan, motion_plan in zip(plans, seq_plan.plans)
    ]
