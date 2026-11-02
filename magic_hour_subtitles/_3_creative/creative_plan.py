"""Canonical CreativePlan contract and ownership freeze (Layer 3 Creative Direction).

Phase 2E Stage 1: Defines the unified, immutable CreativePlan specification.
Composes existing truthful Layer 3 contracts (VisualStylePlan, CaptionTreatmentPlan,
PlacementPlan, MotionStylePlan, MotionSequencePlan) into a single auditable,
deterministic decision envelope. Does NOT perform pixel rendering or alter Layer 4/5.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

from magic_hour_subtitles.core.models import PlacementPlan, VideoInfo, StyleConfig, LayoutConfig, SubtitleState, ResolvedCaptionLine, ResolvedWordStyle
from magic_hour_subtitles._3_creative.creative_context import CreativeContext
from magic_hour_subtitles._3_creative.motion.motion_sequence_plan import MotionSequencePlan, MotionTransition
from magic_hour_subtitles._3_creative.motion.motion_style_plan import MotionStylePlan
from magic_hour_subtitles._3_creative.planning.caption_treatment_director import CaptionTreatmentPlan, VideoStyleBible
from magic_hour_subtitles._3_creative.style.visual_style_plan import VisualStylePlan


CREATIVE_PLAN_SCHEMA_VERSION = "creative_plan.v1"


def deterministic_caption_id(index: int, start: float, end: float) -> str:
    """Generate a stable, deterministic identifier for a caption segment."""
    start_ms = int(round(start * 1000))
    end_ms = int(round(end * 1000))
    return f"cap_{index:04d}_{start_ms:07d}_{end_ms:07d}"


def deterministic_plan_id(video_name: str, caption_count: int, duration_sec: float) -> str:
    """Generate a stable, content-derived identifier for a complete creative plan."""
    clean_name = Path(video_name).stem.replace(" ", "_").replace("-", "_").lower()
    dur_ms = int(round(duration_sec * 1000))
    return f"plan_{clean_name}_{caption_count}c_{dur_ms}ms"


@dataclass(frozen=True)
class SubsystemDegradation:
    """Structured record of a single subsystem fallback or degraded state."""

    subsystem: str  # "placement" | "motion" | "typography" | "vision" | "prosody" | "style"
    degraded: bool = False
    fallback_used: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class CreativePlanDegradation:
    """Consolidated degradation assessment for the entire creative plan."""

    is_degraded: bool = False
    subsystems: tuple[SubsystemDegradation, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.subsystems, tuple):
            object.__setattr__(self, "subsystems", tuple(self.subsystems))


@dataclass(frozen=True)
class CreativePlanProvenance:
    """Complete provenance and audit trail for how creative decisions were derived."""

    schema_version: str = CREATIVE_PLAN_SCHEMA_VERSION
    generator: str = "magic-hour.creative-compiler.v1"
    content_category: str | None = None
    content_format: str | None = None
    profile_confidence: float = 1.0
    prosody_active: bool = False
    director_bible_family: str | None = None
    placement_engine: str = "legacy"
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CreativeTypographyPlan:
    """Resolved video-level typography asset and role assignment."""

    pairing_key: str
    primary_font_key: str
    primary_font_path: str
    highlight_font_key: str
    highlight_font_path: str
    numeric_font_key: str | None = None
    numeric_font_path: str | None = None
    primary_optical_scale: float = 1.0
    highlight_optical_scale: float = 1.0
    font_size: int = 42
    editorial_scale: float = 1.12
    role_font_map: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class CreativeCaption:
    """Immutable creative directives and resolved execution contracts for one caption.

    Holds references to canonical Layer 2 speech timing without becoming a competing
    speech authority. Composes truthful Stage 1-4 contracts directly.
    """

    caption_index: int
    caption_id: str
    start: float
    end: float
    words: tuple[str, ...]
    word_starts: tuple[float, ...]
    word_ends: tuple[float, ...]
    primary_span: tuple[int, ...] = ()
    keyword_spans: tuple[tuple[int, ...], ...] = ()
    prominence_reasons: tuple[str, ...] = ()
    treatment: CaptionTreatmentPlan | None = None
    placement: PlacementPlan | None = None
    motion: MotionStylePlan | None = None
    transition: MotionTransition | None = None
    word_roles: tuple[str, ...] = ()
    resolved_lines: tuple[ResolvedCaptionLine, ...] = ()
    resolved_word_styles: tuple[ResolvedWordStyle, ...] = ()
    design_intensity: str = ""
    design_composition: str = ""
    degraded: bool = False
    fallback_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.words, tuple):
            object.__setattr__(self, "words", tuple(self.words))
        if not isinstance(self.word_starts, tuple):
            object.__setattr__(self, "word_starts", tuple(self.word_starts))
        if not isinstance(self.word_ends, tuple):
            object.__setattr__(self, "word_ends", tuple(self.word_ends))
        if not isinstance(self.primary_span, tuple):
            object.__setattr__(self, "primary_span", tuple(self.primary_span))
        if not isinstance(self.keyword_spans, tuple):
            object.__setattr__(self, "keyword_spans", tuple(tuple(s) for s in self.keyword_spans))
        if not isinstance(self.prominence_reasons, tuple):
            object.__setattr__(self, "prominence_reasons", tuple(self.prominence_reasons))
        if not isinstance(self.word_roles, tuple):
            object.__setattr__(self, "word_roles", tuple(self.word_roles))


@dataclass(frozen=True)
class CreativePlan:
    """The canonical Layer 3 creative decision artifact for a captioned video.

    Represents the complete, versioned, immutable creative intent for how a video
    is to be captioned, composed from Layer 3 evidence and intelligence.
    Downstream Layer 4 Layout and Layer 5 Render consume this contract deterministically.
    """

    schema_version: str
    plan_id: str
    video_id: str
    video_duration: float
    captions: tuple[CreativeCaption, ...]
    visual_style: VisualStylePlan | None = None
    typography: CreativeTypographyPlan | None = None
    bible: VideoStyleBible | None = None
    sequence_plan: MotionSequencePlan | None = None
    degradation: CreativePlanDegradation = field(default_factory=CreativePlanDegradation)
    provenance: CreativePlanProvenance = field(default_factory=CreativePlanProvenance)

    # Only deterministic finalization creates this immutable execution payload.
    # Accessors return detached primitives; callers cannot mutate the saved contract.
    template_id: str | None = None
    template_revision: int | None = None
    source_sha256: str | None = None
    execution_payload: bytes | None = field(default=None, repr=False)
    final_fingerprint: str | None = field(default=None, repr=False, compare=False)
    # The payload is parsed (and each font hash-checked) once per plan; every
    # read builds fresh objects from that parse, so callers stay detached.
    _parsed_execution: tuple[dict[str, Any], dict[str, str]] | None = field(
        default=None, init=False, repr=False, compare=False)

    def _execution_parse(self) -> tuple[dict[str, Any], dict[str, str]]:
        if self._parsed_execution is None:
            import json
            object.__setattr__(self, "_parsed_execution", (json.loads(self.execution_payload), {}))
        return self._parsed_execution

    @property
    def execution_data(self) -> dict[str, Any]:
        if self.execution_payload is None:
            return {}
        from magic_hour_subtitles._3_creative.creative_plan_io import _execution_decode
        raw, assets = self._execution_parse()
        return _execution_decode(raw, assets)

    def _execution_value(self, key: str, default: Any = None) -> Any:
        if self.execution_payload is None or key not in self._execution_parse()[0]:
            return default
        from magic_hour_subtitles._3_creative.creative_plan_io import _execution_decode
        raw, assets = self._execution_parse()
        return _execution_decode(raw[key], assets)

    @property
    def approved_states(self):
        return self._execution_value("approved_states")

    @property
    def execution_style(self):
        return self._execution_value("execution_style")

    @property
    def execution_layout(self):
        return self._execution_value("execution_layout")

    @property
    def execution_video_info(self):
        return self._execution_value("execution_video_info")

    @property
    def execution_compositor(self):
        return self._execution_value("execution_compositor", {})

    @property
    def execution_safety(self):
        return self._execution_value("execution_safety", {})

    def __post_init__(self) -> None:
        if not isinstance(self.captions, tuple):
            object.__setattr__(self, "captions", tuple(self.captions))

    @property
    def caption_count(self) -> int:
        return len(self.captions)

    def to_dict(self) -> dict[str, Any]:
        """Convert the plan to the canonical portable serialization dictionary.

        Delegates to creative_plan_io.creative_plan_to_dict() which handles:
        - Font portability: registry keys, not machine-local paths
        - Layer 2 boundary: CaptionPlan objects excluded from PlacementPlan
        - motion_factors exclusion: runtime acoustic object, not needed for replay
        - Deterministic key ordering for stable JSON output

        For persistence, prefer save_creative_plan() / load_creative_plan() from
        creative_plan_io which also manage fingerprinting and validation gating.
        """
        from magic_hour_subtitles._3_creative.creative_plan_io import creative_plan_to_dict
        return creative_plan_to_dict(self)


def _normalize_serializable_value(val: Any) -> Any:
    """Recursively normalize Enums, Paths, and dict keys for serialization."""
    from enum import Enum
    if isinstance(val, Enum):
        return val.value
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, dict):
        return {str(k): _normalize_serializable_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_normalize_serializable_value(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_normalize_serializable_value(v) for v in val)
    return val


def validate_creative_plan(plan: CreativePlan) -> list[str]:
    """Validate internal consistency and technical safety invariants of a CreativePlan.

    Returns a list of violation messages; an empty list indicates the plan is valid.
    """
    errors: list[str] = []

    if plan.schema_version != CREATIVE_PLAN_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version: {plan.schema_version!r} (expected {CREATIVE_PLAN_SCHEMA_VERSION!r})"
        )

    if plan.final_fingerprint is not None:
        from magic_hour_subtitles._3_creative.creative_plan_io import compute_plan_fingerprint
        if compute_plan_fingerprint(plan) != plan.final_fingerprint:
            errors.append("Finalized CreativePlan was modified after approval")
    execution = plan.execution_data
    approved_states = execution.get("approved_states")
    if approved_states is not None:
        if (plan.template_id != execution.get("template_id")
                or plan.template_revision != execution.get("template_revision")
                or plan.source_sha256 != execution.get("source_sha256")):
            errors.append("Final execution identity differs from CreativePlan identity")
        import math
        import re
        if not plan.source_sha256 or not re.fullmatch(r"[0-9a-f]{64}", plan.source_sha256):
            errors.append("Execution plan requires a SHA-256 source identity")
        if execution.get("execution_style") is None or execution.get("execution_layout") is None or execution.get("execution_video_info") is None:
            errors.append("Execution plan requires resolved style, layout and video metadata")
        if plan.template_id is not None and (plan.template_revision is None or plan.template_revision < 1):
            errors.append("Execution template requires a positive revision")
        for i, state in enumerate(approved_states):
            if (not math.isfinite(state.start) or not math.isfinite(state.end)
                    or state.start < 0 or state.end <= state.start):
                errors.append(f"Execution state {i} has invalid timing")
        if not plan.captions and not approved_states:
            return errors  # Valid no-speech production output.
    if not plan.captions:
        errors.append("CreativePlan has empty captions tuple; at least one caption is required.")
        return errors

    seen_ids: set[str] = set()
    prev_start: float = -1.0

    for i, c in enumerate(plan.captions):
        if c.caption_index != i:
            errors.append(f"Caption at index {i} has mismatched caption_index {c.caption_index}")

        if c.caption_id in seen_ids:
            errors.append(f"Duplicate caption_id detected: {c.caption_id!r}")
        seen_ids.add(c.caption_id)

        if c.start < prev_start - 1e-6:
            errors.append(
                f"Caption {i} start {c.start:.3f}s precedes previous caption start {prev_start:.3f}s (out of order)"
            )
        prev_start = c.start

        if c.end < c.start:
            errors.append(f"Caption {i} end {c.end:.3f}s precedes start {c.start:.3f}s")

        word_count = len(c.words)
        import math
        if c.resolved_word_styles and len(c.resolved_word_styles) != word_count:
            errors.append(f"Caption {i} resolved typography must cover every source word")
        for role in c.resolved_word_styles:
            if (not role.font_path or not math.isfinite(role.scale) or role.scale <= 0
                    or role.blend_mode not in (None, "normal", "difference")):
                errors.append(f"Caption {i} has invalid resolved typography")
        if c.resolved_lines:
            covered = [k for row in c.resolved_lines for k in row.indices]
            if sorted(covered) != list(range(word_count)) or any(
                row.word_end <= row.word_start or row.alignment not in ('left', 'right', 'center', 'justify')
                for row in c.resolved_lines
            ):
                errors.append(f"Caption {i} resolved rows must cover source words exactly once with valid alignment")
        if len(c.word_starts) != word_count or len(c.word_ends) != word_count:
            errors.append(
                f"Caption {i} has mismatched word lengths: words={word_count}, "
                f"starts={len(c.word_starts)}, ends={len(c.word_ends)}"
            )

        for s_idx, span in enumerate(c.keyword_spans):
            for w_idx in span:
                if not (0 <= w_idx < word_count):
                    errors.append(f"Caption {i} keyword_span {s_idx} contains out-of-range word index {w_idx}")

        for w_idx in c.primary_span:
            if not (0 <= w_idx < word_count):
                errors.append(f"Caption {i} primary_span contains out-of-range word index {w_idx}")

        if c.placement is not None and c.placement.placement is not None:
            anchor = c.placement.placement.name.lower()
            if anchor.startswith(("top", "upper")):
                errors.append(f"Caption {i} requests illegal upper/top anchor: {anchor!r}")

        if c.motion is not None:
            if c.motion.caption_enter_duration_ms < 0:
                errors.append(f"Caption {i} motion has negative entrance duration")
            if c.motion.word_reveal_duration_ms < 0:
                errors.append(f"Caption {i} motion has negative word reveal duration")

    return errors
