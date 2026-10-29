"""Deterministic Layer 3 CreativePlan Compiler & Equivalence Verification.

Phase 2E Stage 2: Coordinates existing Layer 3 creative subsystems into the
canonical, versioned, immutable CreativePlan contract.

Subsystems coordinated (not reimplemented):
- CaptionTreatmentDirector & CaptionTreatmentPlan
- FONT_REGISTRY, FONT_PAIRS, resolve_font_pair
- resolve_visual_style_plan & VisualStylePlan
- resolve_motion_sequence_plan & MotionSequencePlan
- PlacementPlanner / plan_normal_mode_placements / plan_spatiotemporal

Does NOT alter Layer 4 layout geometry or Layer 5 pixel rendering.
Runs beside existing production planning in shadow mode to verify equivalence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

from magic_hour_subtitles.core.models import (
    CaptionPlan,
    ContentCategory,
    LayoutConfig,
    PlacementPlan,
    StyleConfig,
    VideoInfo,
)
from magic_hour_subtitles._3_creative.creative_context import CreativeContext
from magic_hour_subtitles._3_creative.creative_plan import (
    CREATIVE_PLAN_SCHEMA_VERSION,
    CreativeCaption,
    CreativePlan,
    CreativePlanDegradation,
    CreativePlanProvenance,
    CreativeTypographyPlan,
    SubsystemDegradation,
    deterministic_caption_id,
    deterministic_plan_id,
    validate_creative_plan,
)
from magic_hour_subtitles._3_creative.motion.motion_sequence_plan import (
    MotionSequencePlan,
    MotionTransition,
    resolve_motion_sequence_plan,
)
from magic_hour_subtitles._3_creative.motion.motion_style_plan import MotionStylePlan
from magic_hour_subtitles._3_creative.planning.caption_treatment_director import (
    CaptionTreatmentDirector,
    CaptionTreatmentPlan,
    VideoStyleBible,
)
from magic_hour_subtitles._3_creative.style.style_library import FONT_PAIRINGS
from magic_hour_subtitles._3_creative.style.visual_style_plan import VisualStylePlan
from magic_hour_subtitles._3_creative.typography.typography import FONT_PAIRS, FONT_REGISTRY


class EquivalenceLevel(str, Enum):
    """Categorization of decision equivalence between compiler and runtime."""

    EXACT = "exact"
    SEMANTICALLY_EQUIVALENT = "semantically_equivalent"
    EXPECTED_DIFFERENCE = "expected_difference"
    REGRESSION = "regression"


@dataclass(frozen=True)
class MismatchRecord:
    """Detailed record of a specific decision mismatch."""

    category: str  # "timing" | "treatment" | "typography" | "visual_style" | "placement" | "motion" | "sequence"
    caption_index: int | None
    field_name: str
    expected_runtime: Any
    compiled_plan: Any
    severity: EquivalenceLevel = EquivalenceLevel.REGRESSION
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "caption_index": self.caption_index,
            "field_name": self.field_name,
            "expected_runtime": str(self.expected_runtime),
            "compiled_plan": str(self.compiled_plan),
            "severity": self.severity.value,
            "details": self.details,
        }


@dataclass(frozen=True)
class EquivalenceReport:
    """Consolidated report comparing compiled CreativePlan against runtime state."""

    is_equivalent: bool
    level: EquivalenceLevel
    captions_compared: int
    mismatches: tuple[MismatchRecord, ...] = ()
    summary: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_equivalent": self.is_equivalent,
            "level": self.level.value,
            "captions_compared": self.captions_compared,
            "mismatch_count": len(self.mismatches),
            "summary": dict(self.summary),
            "mismatches": [m.to_dict() for m in self.mismatches],
        }


def _find_font_key_by_path(path: str | Path | None) -> str | None:
    """Find canonical FONT_REGISTRY key matching a font path."""
    if not path:
        return None
    target_name = Path(path).name
    for k, f in sorted(
        FONT_REGISTRY.items(),
        key=lambda item: (item[1].is_alias, item[0].startswith("library_"), len(item[0])),
    ):
        if str(f.path) == str(path) or f.path.name == target_name:
            return f.key
    return None


def _resolve_typography_plan(
    pairing_key: str | None,
    style: StyleConfig,
    bible: VideoStyleBible | None = None,
    creative_profile: Any | None = None,
    is_normal_mode: bool = False,
) -> tuple[CreativeTypographyPlan, SubsystemDegradation | None]:
    """Resolve CreativeTypographyPlan and evaluate typography degradation truth."""
    degradation: SubsystemDegradation | None = None

    primary_path = None
    highlight_path = None
    primary_key = None
    highlight_key = None
    primary_opt = 1.0
    highlight_opt = 1.0

    if style.font_path:
        primary_path = str(style.font_path)
        primary_key = _find_font_key_by_path(primary_path)
        if primary_key and primary_key in FONT_REGISTRY:
            primary_opt = FONT_REGISTRY[primary_key].optical_scale

    if style.editorial_font_path:
        highlight_path = str(style.editorial_font_path)
        highlight_key = _find_font_key_by_path(highlight_path)
        if highlight_key and highlight_key in FONT_REGISTRY:
            highlight_opt = FONT_REGISTRY[highlight_key].optical_scale

    pair_key = pairing_key or getattr(style, "font_pair", None)

    if not primary_path or not highlight_path:
        if is_normal_mode or not pair_key:
            pair_key = pair_key or "clean_information"

        p_scale = 1.0
        h_scale = 1.0

        if pair_key in FONT_PAIRS:
            pair_def = FONT_PAIRS[pair_key]
            primary_key = primary_key or pair_def.primary_font
            highlight_key = highlight_key or pair_def.highlight_font
            p_scale = pair_def.primary_scale
            h_scale = pair_def.highlight_scale
        elif pair_key in FONT_PAIRINGS:
            pair_item = FONT_PAIRINGS[pair_key].pair
            primary_key = primary_key or pair_item.primary_font
            highlight_key = highlight_key or pair_item.highlight_font
            p_scale = getattr(pair_item, "primary_scale", 1.0)
            h_scale = getattr(pair_item, "highlight_scale", 1.0)
        else:
            pair_key = "bold_punchy"
            pair_def = FONT_PAIRS[pair_key]
            primary_key = primary_key or pair_def.primary_font
            highlight_key = highlight_key or pair_def.highlight_font
            p_scale = 1.0
            h_scale = 1.0
            degradation = SubsystemDegradation(
                subsystem="typography",
                degraded=True,
                fallback_used="bold_punchy",
                reason=f"Unknown font pairing key: {pairing_key!r}",
            )

        primary_cfg = FONT_REGISTRY.get(primary_key)
        highlight_cfg = FONT_REGISTRY.get(highlight_key)

        if not primary_path:
            primary_path = str(primary_cfg.path) if primary_cfg else str(style.font_path or "")
            primary_opt = p_scale * (primary_cfg.optical_scale if primary_cfg else 1.0)
        if not highlight_path:
            highlight_path = str(highlight_cfg.path) if highlight_cfg else str(style.editorial_font_path or primary_path)
            highlight_opt = h_scale * (highlight_cfg.optical_scale if highlight_cfg else 1.0)

    primary_key = primary_key or "base"
    highlight_key = highlight_key or "accent"
    pair_key = pair_key or "custom"

    # Resolve numeric font debt (formerly unpacked in pipeline.py lines ~898-900)
    numeric_key = None
    numeric_path = None
    if bible and bible.numeric_font:
        if bible.numeric_font in FONT_REGISTRY:
            numeric_key = bible.numeric_font
            numeric_path = str(FONT_REGISTRY[bible.numeric_font].path)
        else:
            degradation = SubsystemDegradation(
                subsystem="typography",
                degraded=True,
                fallback_used=primary_key,
                reason=f"Requested numeric font {bible.numeric_font!r} not in FONT_REGISTRY",
            )

    role_map: dict[str, str] = {
        "base": primary_key,
        "accent": highlight_key,
    }
    if numeric_key:
        role_map["numeric"] = numeric_key
    if bible and bible.impact_font and bible.impact_font in FONT_REGISTRY:
        role_map["impact"] = bible.impact_font
    if bible and bible.secondary_accent_font and bible.secondary_accent_font in FONT_REGISTRY:
        role_map["secondary_accent"] = bible.secondary_accent_font

    if creative_profile is not None and hasattr(creative_profile, "accent_roles"):
        for r in getattr(creative_profile, "accent_roles", ()):
            r_val = getattr(r, "value", str(r))
            role_map[r_val] = highlight_key

    typo_plan = CreativeTypographyPlan(
        pairing_key=pair_key,
        primary_font_key=primary_key,
        primary_font_path=primary_path,
        highlight_font_key=highlight_key,
        highlight_font_path=highlight_path,
        numeric_font_key=numeric_key,
        numeric_font_path=numeric_path,
        primary_optical_scale=round(primary_opt, 4),
        highlight_optical_scale=round(highlight_opt, 4),
        font_size=style.font_size,
        editorial_scale=style.editorial_scale,
        role_font_map=role_map,
    )
    return typo_plan, degradation


def _resolve_glow_debt_in_visual_style(
    visual_style: VisualStylePlan | None,
    bible: VideoStyleBible | None,
) -> VisualStylePlan | None:
    """Resolve pipeline glow debt (formerly in pipeline.py ~902-918) into VisualStylePlan."""
    if visual_style is None or bible is None or not bible.glow_family:
        return visual_style
    if (visual_style.provenance.source == "caption_style_preset"
            and visual_style.provenance.preset_name == "tech-premium"):
        # The resolved technical identity owns both accent and glow; the
        # legacy bible default must not recolor it during compilation.
        return visual_style

    # Palette registry scored palettes (e.g. chromatic evidence) are authoritative over default glow accent
    palette_has_authority = (
        visual_style.provenance is not None
        and visual_style.provenance.source == "palette_registry"
        and bool(visual_style.provenance.palette_id)
    )

    if bible.glow_family == "crisp_tech_glow":
        new_backing = replace(
            visual_style.backing,
            white_glow_color=(0, 229, 255),
            white_glow_alpha=55,
            white_glow_highlight_alpha=85,
        )
        pal_kwargs: dict[str, Any] = {"glow_rgb": (0, 229, 255)}
        if not palette_has_authority:
            pal_kwargs["accent"] = "#4DF4FF"
        new_palette = replace(visual_style.palette, **pal_kwargs)
        return replace(visual_style, backing=new_backing, palette=new_palette)
    elif bible.glow_family == "warm_white":
        new_backing = replace(
            visual_style.backing,
            white_glow_color=(255, 246, 230),
            white_glow_alpha=55,
            white_glow_highlight_alpha=80,
        )
        pal_kwargs = {"glow_rgb": (255, 246, 230)}
        if not palette_has_authority:
            pal_kwargs["accent"] = "#FFF7EB"
        new_palette = replace(visual_style.palette, **pal_kwargs)
        return replace(visual_style, backing=new_backing, palette=new_palette)

    return visual_style


def compile_creative_plan(
    plans: Sequence[CaptionPlan],
    video_info: VideoInfo,
    *,
    context: CreativeContext | None = None,
    style: StyleConfig | None = None,
    layout: LayoutConfig | None = None,
    category: ContentCategory | str | None = None,
    creative_profile: Any | None = None,
    visual_style: VisualStylePlan | None = None,
    bible: VideoStyleBible | None = None,
    treatment_plans: Sequence[CaptionTreatmentPlan] | None = None,
    placement_plans: Sequence[PlacementPlan] | None = None,
    sequence_plan: MotionSequencePlan | None = None,
    placement_engine: str = "legacy",
    cut_timestamps: Sequence[float] = (),
    is_creative_engine: bool = True,
    is_normal_mode: bool = False,
    prosody_active: bool = False,
    word_prominence: Sequence[Sequence[Any]] | None = None,
    video_name: str | None = None,
    diagnostics: dict[str, Any] | None = None,
    template: Any = None,
) -> CreativePlan:
    """Compile canonical Layer 3 CreativePlan from truthful subsystem inputs.

    Inputs & Ownership:
    - plans: Canonical Layer 2 speech captions and semantic spans (timing authority).
    - video_info: Layer 0 dimensions, fps, duration.
    - context: Immutable upstream evidence envelope (speech, vision, classification).
    - style: Baseline style configuration for typography and motion defaults.
    - layout: Layout configuration.
    - category: Content classification category.
    - creative_profile: Profile from CreativeProfiler (intent, mood, density).
    - visual_style: Video-wide palette, backing, shadow, and edge treatment.
    - bible: VideoStyleBible from CaptionTreatmentDirector.
    - treatment_plans: Pre-resolved treatments or None to resolve via director.
    - placement_plans: Pre-resolved placement plans or None.
    - sequence_plan: Pre-resolved MotionSequencePlan or None to resolve.
    - placement_engine: "legacy" or "spatiotemporal".
    - cut_timestamps: Video cut timestamps for sequence reset preservation.
    - is_creative_engine: True for Creative V3 motion timing constants.
    - is_normal_mode: True if NORMAL subtitle mode (bypasses creative routing).
    - prosody_active: True if acoustic prosody signals influenced decisions.
    - word_prominence: Acoustic/lexical prominence scores.
    - video_name: Name used for deterministic plan identity.
    - diagnostics: Diagnostic information for audit provenance.
    """
    if style is None:
        style = StyleConfig()

    if template is not None:
        from magic_hour_subtitles._3_creative.style.template_adaptation import adapt_template_plans
        plans = adapt_template_plans(plans, template, word_prominence,
                                     style=style, layout=layout or LayoutConfig(), video_info=video_info)

    # 1. Deterministic Video & Plan ID
    v_name = video_name or (getattr(video_info, "path", None) or "video.mp4")
    plan_id = deterministic_plan_id(str(v_name), len(plans), video_info.duration)

    # 2. Category & Normal Mode Resolution
    effective_category: ContentCategory | None = None
    if category is not None:
        if isinstance(category, ContentCategory):
            effective_category = category
        elif isinstance(category, str):
            try:
                effective_category = ContentCategory(category)
            except ValueError:
                effective_category = ContentCategory.OTHER
    elif context and context.classification and context.classification.category:
        effective_category = context.classification.category

    degraded_subsystems: list[SubsystemDegradation] = []

    # 3. Treatment Compilation
    resolved_treatments: list[CaptionTreatmentPlan] | None = None
    resolved_bible: VideoStyleBible | None = bible

    if is_normal_mode or template is not None:
        # Resolved templates own styling; category direction must not replace it.
        # NORMAL mode: conventional, safe, fixed rendering. Creative treatments bypassed.
        resolved_treatments = None
        resolved_bible = None
    else:
        all_words = [w for p in plans for w in p.caption.words]
        director = CaptionTreatmentDirector()

        if resolved_bible is None:
            resolved_bible = director.plan_video(
                all_words,
                effective_category or ContentCategory.OTHER,
            )

        if treatment_plans is not None:
            resolved_treatments = list(treatment_plans)
        else:
            resolved_treatments = director.plan_captions(
                list(plans),
                resolved_bible,
                word_prominence=word_prominence,
            )

    # 4. Typography Compilation (resolves pipeline numeric font debt)
    pairing_key = (
        resolved_bible.primary_font_pairing
        if resolved_bible
        else getattr(style, "font_pair", None)
    )
    pairing_key = getattr(pairing_key, "key", pairing_key)
    typography_plan, typo_deg = _resolve_typography_plan(
        pairing_key,
        style,
        bible=resolved_bible,
        creative_profile=creative_profile,
        is_normal_mode=is_normal_mode,
    )
    if typo_deg:
        degraded_subsystems.append(typo_deg)

    # 5. Visual Style Compilation (resolves pipeline glow debt)
    final_visual_style = _resolve_glow_debt_in_visual_style(visual_style, resolved_bible)

    # 6. Motion & Sequence Compilation (single modulation principle)
    resolved_seq_plan: MotionSequencePlan | None = sequence_plan
    resolved_motion_plans: tuple[MotionStylePlan, ...] = ()
    resolved_transitions: tuple[MotionTransition, ...] = ()

    if template is not None and template.motion is not None:
        resolved_seq_plan = None
        resolved_motion_plans = tuple(template.motion for _ in plans)
    elif is_normal_mode:
        # NORMAL mode: no creative motion modulation
        resolved_seq_plan = None
    else:
        if resolved_seq_plan is None:
            # If plans already carry treatment_plans, use them; otherwise attach
            plans_for_motion = [
                replace(plans[i], treatment_plan=resolved_treatments[i])
                if resolved_treatments and i < len(resolved_treatments) and getattr(plans[i], "treatment_plan", None) is None
                else plans[i]
                for i in range(len(plans))
            ]
            resolved_seq_plan = resolve_motion_sequence_plan(
                plans_for_motion,
                style,
                is_creative_engine=is_creative_engine,
                cut_timestamps=cut_timestamps,
            )
        resolved_motion_plans = resolved_seq_plan.plans
        resolved_transitions = resolved_seq_plan.transitions

    # 7. Captions Assembly (preserving speech truth)
    compiled_captions: list[CreativeCaption] = []
    for i, plan in enumerate(plans):
        c_start = float(plan.caption.start)
        c_end = float(plan.caption.end)
        words_tuple = tuple(w.text for w in plan.caption.words)
        starts_tuple = tuple(float(w.start) for w in plan.caption.words)
        ends_tuple = tuple(float(w.end) for w in plan.caption.words)

        cap_id = deterministic_caption_id(i, c_start, c_end)

        treatment = (
            resolved_treatments[i]
            if resolved_treatments and i < len(resolved_treatments)
            else getattr(plan, "treatment_plan", None)
        )
        placement = (
            placement_plans[i]
            if placement_plans and i < len(placement_plans)
            else getattr(plan, "placement", None)
        )
        motion = (
            resolved_motion_plans[i]
            if resolved_motion_plans and i < len(resolved_motion_plans)
            else getattr(plan, "motion_style_plan", None)
        )
        transition = (
            resolved_transitions[i]
            if resolved_transitions and i < len(resolved_transitions)
            else None
        )

        # Word roles assignment
        word_roles: list[str] = []
        for w_idx, w in enumerate(plan.caption.words):
            if plan.primary_span and w_idx in plan.primary_span:
                word_roles.append(treatment.emphasis_role.value if treatment else "hero")
            elif plan.keyword_spans and any(w_idx in s for s in plan.keyword_spans):
                word_roles.append("keyword")
            elif w.text.strip().isdigit() and typography_plan.numeric_font_key:
                word_roles.append("numeric")
            else:
                word_roles.append("base")

        caption_degraded = False
        fallback_reason = None
        if placement is not None and getattr(placement, "degraded", False):
            caption_degraded = True
            fallback_reason = getattr(placement, "fallback_reason", "placement_degraded")

        compiled_captions.append(
            CreativeCaption(
                caption_index=i,
                caption_id=cap_id,
                start=c_start,
                end=c_end,
                words=words_tuple,
                word_starts=starts_tuple,
                word_ends=ends_tuple,
                primary_span=tuple(plan.primary_span) if plan.primary_span else (),
                keyword_spans=tuple(tuple(s) for s in plan.keyword_spans) if plan.keyword_spans else (),
                prominence_reasons=tuple(plan.prominence_reasons) if plan.prominence_reasons else (),
                treatment=treatment,
                placement=placement,
                motion=motion,
                transition=transition,
                word_roles=tuple(word_roles),
                resolved_lines=plan.resolved_lines,
                resolved_word_styles=plan.resolved_word_styles,
                design_intensity=plan.design_intensity,
                design_composition=plan.design_composition,
                degraded=caption_degraded,
                fallback_reason=fallback_reason,
            )
        )

    # 8. Degradation Synthesis
    if any(c.degraded for c in compiled_captions):
        degraded_subsystems.append(
            SubsystemDegradation(
                subsystem="placement",
                degraded=True,
                reason="One or more captions used degraded placement fallback",
            )
        )

    plan_degradation = CreativePlanDegradation(
        is_degraded=bool(degraded_subsystems),
        subsystems=tuple(degraded_subsystems),
    )

    # 9. Provenance Synthesis
    profile_conf = 1.0
    if creative_profile and hasattr(creative_profile, "confidence"):
        profile_conf = float(creative_profile.confidence)
    elif context and context.classification and hasattr(context.classification, "confidence"):
        profile_conf = float(context.classification.confidence)

    bible_fam = resolved_bible.glow_family if resolved_bible else None

    plan_provenance = CreativePlanProvenance(
        schema_version=CREATIVE_PLAN_SCHEMA_VERSION,
        generator="magic-hour.creative-compiler.v1",
        content_category=effective_category.value if effective_category else ("normal" if is_normal_mode else None),
        content_format=getattr(context.content_profile, "presentation_format", None).value if context and context.content_profile and getattr(context.content_profile, "presentation_format", None) else None,
        profile_confidence=profile_conf,
        prosody_active=prosody_active,
        director_bible_family=bible_fam,
        placement_engine=placement_engine,
        diagnostics=dict(diagnostics or {}),
    )

    # 10. Assemble and Validate Plan
    plan = CreativePlan(
        schema_version=CREATIVE_PLAN_SCHEMA_VERSION,
        plan_id=plan_id,
        video_id=str(v_name),
        video_duration=round(video_info.duration, 4),
        captions=tuple(compiled_captions),
        visual_style=final_visual_style,
        typography=typography_plan,
        bible=resolved_bible,
        sequence_plan=resolved_seq_plan,
        degradation=plan_degradation,
        provenance=plan_provenance,
        template_id=template.template_id if template is not None else None,
        template_revision=template.version if template is not None else None,
    )

    errors = validate_creative_plan(plan)
    if errors and plans:
        raise ValueError(f"Compiled CreativePlan failed validation: {'; '.join(errors)}")

    return plan


def compare_creative_plan_to_runtime(
    plan: CreativePlan,
    runtime_captions: Sequence[CaptionPlan],
    runtime_style: StyleConfig,
    *,
    runtime_layout: LayoutConfig | None = None,
    runtime_treatments: Sequence[CaptionTreatmentPlan] | None = None,
    runtime_placements: Sequence[PlacementPlan] | None = None,
    runtime_motion_plans: Sequence[MotionStylePlan] | None = None,
    runtime_sequence_plan: MotionSequencePlan | None = None,
    runtime_bible: VideoStyleBible | None = None,
    runtime_visual_style: VisualStylePlan | None = None,
    tolerance: float = 1e-4,
) -> EquivalenceReport:
    """Compare compiled CreativePlan against runtime state to prove equivalence.

    Examines:
    - Caption count, order, speech timing, words, spans
    - Treatments (intent, role, effect, animation)
    - Typography (resolved font paths, numeric font)
    - Visual style (glow, palette backing)
    - Placement (anchors, coords, bounding boxes)
    - Motion & sequence (durations, scales, transitions, multipliers)
    """
    mismatches: list[MismatchRecord] = []
    summary: dict[str, int] = {
        "timing_mismatches": 0,
        "treatment_mismatches": 0,
        "typography_mismatches": 0,
        "visual_style_mismatches": 0,
        "placement_mismatches": 0,
        "motion_mismatches": 0,
        "sequence_mismatches": 0,
    }

    N = len(plan.captions)
    if N != len(runtime_captions):
        mismatches.append(
            MismatchRecord(
                category="timing",
                caption_index=None,
                field_name="caption_count",
                expected_runtime=len(runtime_captions),
                compiled_plan=N,
                severity=EquivalenceLevel.REGRESSION,
                details=f"Caption count mismatch: compiled {N} vs runtime {len(runtime_captions)}",
            )
        )
        summary["timing_mismatches"] += 1
        return EquivalenceReport(
            is_equivalent=False,
            level=EquivalenceLevel.REGRESSION,
            captions_compared=0,
            mismatches=tuple(mismatches),
            summary=summary,
        )

    # 1. Compare Typography
    if plan.typography is not None:
        if runtime_style.font_path and plan.typography.primary_font_path != str(runtime_style.font_path):
            mismatches.append(
                MismatchRecord(
                    category="typography",
                    caption_index=None,
                    field_name="primary_font_path",
                    expected_runtime=str(runtime_style.font_path),
                    compiled_plan=plan.typography.primary_font_path,
                    severity=EquivalenceLevel.REGRESSION,
                    details="Primary font path mismatch",
                )
            )
            summary["typography_mismatches"] += 1

        if runtime_style.editorial_font_path and plan.typography.highlight_font_path != str(runtime_style.editorial_font_path):
            mismatches.append(
                MismatchRecord(
                    category="typography",
                    caption_index=None,
                    field_name="highlight_font_path",
                    expected_runtime=str(runtime_style.editorial_font_path),
                    compiled_plan=plan.typography.highlight_font_path,
                    severity=EquivalenceLevel.REGRESSION,
                    details="Highlight font path mismatch",
                )
            )
            summary["typography_mismatches"] += 1

        if runtime_style.numeric_font_path and plan.typography.numeric_font_path != str(runtime_style.numeric_font_path):
            mismatches.append(
                MismatchRecord(
                    category="typography",
                    caption_index=None,
                    field_name="numeric_font_path",
                    expected_runtime=str(runtime_style.numeric_font_path),
                    compiled_plan=plan.typography.numeric_font_path,
                    severity=EquivalenceLevel.REGRESSION,
                    details="Numeric font path mismatch (resolved debt)",
                )
            )
            summary["typography_mismatches"] += 1

    # 2. Compare Visual Style & Glow Debt
    if plan.visual_style is not None and runtime_bible is not None and runtime_bible.glow_family:
        if runtime_style.white_glow_color:
            expected_rgb = tuple(runtime_style.white_glow_color[:3])
            plan_rgb = tuple(plan.visual_style.backing.white_glow_color[:3])
            if plan_rgb != expected_rgb:
                mismatches.append(
                    MismatchRecord(
                        category="visual_style",
                        caption_index=None,
                        field_name="white_glow_color",
                        expected_runtime=expected_rgb,
                        compiled_plan=plan_rgb,
                        severity=EquivalenceLevel.REGRESSION,
                        details="Glow color mismatch (resolved glow debt)",
                    )
                )
                summary["visual_style_mismatches"] += 1

    # 3. Compare Captions
    for i in range(N):
        c = plan.captions[i]
        r_plan = runtime_captions[i]

        # Timing & speech truth
        if abs(c.start - r_plan.caption.start) > tolerance:
            mismatches.append(
                MismatchRecord(
                    category="timing",
                    caption_index=i,
                    field_name="start",
                    expected_runtime=r_plan.caption.start,
                    compiled_plan=c.start,
                    severity=EquivalenceLevel.REGRESSION,
                )
            )
            summary["timing_mismatches"] += 1

        if abs(c.end - r_plan.caption.end) > tolerance:
            mismatches.append(
                MismatchRecord(
                    category="timing",
                    caption_index=i,
                    field_name="end",
                    expected_runtime=r_plan.caption.end,
                    compiled_plan=c.end,
                    severity=EquivalenceLevel.REGRESSION,
                )
            )
            summary["timing_mismatches"] += 1

        r_words = tuple(w.text for w in r_plan.caption.words)
        if c.words != r_words:
            mismatches.append(
                MismatchRecord(
                    category="timing",
                    caption_index=i,
                    field_name="words",
                    expected_runtime=r_words,
                    compiled_plan=c.words,
                    severity=EquivalenceLevel.REGRESSION,
                )
            )
            summary["timing_mismatches"] += 1

        r_starts = tuple(float(w.start) for w in r_plan.caption.words)
        if len(c.word_starts) != len(r_starts) or any(abs(a - b) > tolerance for a, b in zip(c.word_starts, r_starts)):
            mismatches.append(
                MismatchRecord(
                    category="timing",
                    caption_index=i,
                    field_name="word_starts",
                    expected_runtime=r_starts,
                    compiled_plan=c.word_starts,
                    severity=EquivalenceLevel.REGRESSION,
                )
            )
            summary["timing_mismatches"] += 1

        # Spans
        r_primary = tuple(r_plan.primary_span) if r_plan.primary_span else ()
        if c.primary_span != r_primary:
            mismatches.append(
                MismatchRecord(
                    category="timing",
                    caption_index=i,
                    field_name="primary_span",
                    expected_runtime=r_primary,
                    compiled_plan=c.primary_span,
                    severity=EquivalenceLevel.REGRESSION,
                )
            )
            summary["timing_mismatches"] += 1

        # Treatment
        if runtime_treatments and i < len(runtime_treatments):
            r_treat = runtime_treatments[i]
            if c.treatment is not None:
                if c.treatment.intent != r_treat.intent:
                    mismatches.append(
                        MismatchRecord(
                            category="treatment",
                            caption_index=i,
                            field_name="intent",
                            expected_runtime=r_treat.intent,
                            compiled_plan=c.treatment.intent,
                            severity=EquivalenceLevel.REGRESSION,
                        )
                    )
                    summary["treatment_mismatches"] += 1
                if c.treatment.emphasis_role != r_treat.emphasis_role:
                    mismatches.append(
                        MismatchRecord(
                            category="treatment",
                            caption_index=i,
                            field_name="emphasis_role",
                            expected_runtime=r_treat.emphasis_role,
                            compiled_plan=c.treatment.emphasis_role,
                            severity=EquivalenceLevel.REGRESSION,
                        )
                    )
                    summary["treatment_mismatches"] += 1
                if c.treatment.animation_profile != r_treat.animation_profile:
                    mismatches.append(
                        MismatchRecord(
                            category="treatment",
                            caption_index=i,
                            field_name="animation_profile",
                            expected_runtime=r_treat.animation_profile,
                            compiled_plan=c.treatment.animation_profile,
                            severity=EquivalenceLevel.REGRESSION,
                        )
                    )
                    summary["treatment_mismatches"] += 1

        # Placement
        if runtime_placements and i < len(runtime_placements):
            r_plc = runtime_placements[i]
            if c.placement is not None:
                if c.placement.placement.name != r_plc.placement.name:
                    mismatches.append(
                        MismatchRecord(
                            category="placement",
                            caption_index=i,
                            field_name="anchor",
                            expected_runtime=r_plc.placement.name,
                            compiled_plan=c.placement.placement.name,
                            severity=EquivalenceLevel.REGRESSION,
                        )
                    )
                    summary["placement_mismatches"] += 1
                if abs(c.placement.placement.y - r_plc.placement.y) > 1.0:
                    mismatches.append(
                        MismatchRecord(
                            category="placement",
                            caption_index=i,
                            field_name="y_coordinate",
                            expected_runtime=r_plc.placement.y,
                            compiled_plan=c.placement.placement.y,
                            severity=EquivalenceLevel.REGRESSION,
                        )
                    )
                    summary["placement_mismatches"] += 1

        # Motion & Sequence
        r_motion = (
            runtime_motion_plans[i]
            if runtime_motion_plans and i < len(runtime_motion_plans)
            else getattr(r_plan, "motion_style_plan", None)
        )
        if r_motion is not None and c.motion is not None:
            if abs(c.motion.caption_enter_duration_ms - r_motion.caption_enter_duration_ms) > 1:
                mismatches.append(
                    MismatchRecord(
                        category="motion",
                        caption_index=i,
                        field_name="caption_enter_duration_ms",
                        expected_runtime=r_motion.caption_enter_duration_ms,
                        compiled_plan=c.motion.caption_enter_duration_ms,
                        severity=EquivalenceLevel.REGRESSION,
                    )
                )
                summary["motion_mismatches"] += 1

            if abs(c.motion.word_reveal_duration_ms - r_motion.word_reveal_duration_ms) > 1:
                mismatches.append(
                    MismatchRecord(
                        category="motion",
                        caption_index=i,
                        field_name="word_reveal_duration_ms",
                        expected_runtime=r_motion.word_reveal_duration_ms,
                        compiled_plan=c.motion.word_reveal_duration_ms,
                        severity=EquivalenceLevel.REGRESSION,
                    )
                )
                summary["motion_mismatches"] += 1

            # Sequence provenance multiplier
            if abs(c.motion.provenance.sequence_enter_multiplier - r_motion.provenance.sequence_enter_multiplier) > 1e-4:
                mismatches.append(
                    MismatchRecord(
                        category="sequence",
                        caption_index=i,
                        field_name="sequence_enter_multiplier",
                        expected_runtime=r_motion.provenance.sequence_enter_multiplier,
                        compiled_plan=c.motion.provenance.sequence_enter_multiplier,
                        severity=EquivalenceLevel.REGRESSION,
                    )
                )
                summary["sequence_mismatches"] += 1

        if runtime_sequence_plan and i < len(runtime_sequence_plan.transitions):
            r_tr = runtime_sequence_plan.transitions[i]
            if c.transition is not None:
                if c.transition.transition_kind != r_tr.transition_kind:
                    mismatches.append(
                        MismatchRecord(
                            category="sequence",
                            caption_index=i,
                            field_name="transition_kind",
                            expected_runtime=r_tr.transition_kind,
                            compiled_plan=c.transition.transition_kind,
                            severity=EquivalenceLevel.REGRESSION,
                        )
                    )
                    summary["sequence_mismatches"] += 1
                if c.transition.is_reset != r_tr.is_reset:
                    mismatches.append(
                        MismatchRecord(
                            category="sequence",
                            caption_index=i,
                            field_name="is_reset",
                            expected_runtime=r_tr.is_reset,
                            compiled_plan=c.transition.is_reset,
                            severity=EquivalenceLevel.REGRESSION,
                        )
                    )
                    summary["sequence_mismatches"] += 1

    is_equiv = len(mismatches) == 0
    level = EquivalenceLevel.EXACT if is_equiv else EquivalenceLevel.REGRESSION

    return EquivalenceReport(
        is_equivalent=is_equiv,
        level=level,
        captions_compared=N,
        mismatches=tuple(mismatches),
        summary=summary,
    )


def creative_plan_to_layout_input(
    plan: CreativePlan,
    plans: Sequence[CaptionPlan],
    style: StyleConfig,
) -> tuple[list[CaptionPlan], list[PlacementPlan], StyleConfig]:
    """Thin deterministic execution adapter projecting canonical CreativePlan to Layer 4 Layout inputs.

    Invariants:
    - Layer 2 Speech Authority: preserves words, boundaries, and ordering unchanged.
    - Layer 3 Creative Authority: extracts pre-resolved treatments, motion style plans,
      placements, typography paths, and visual styles without creative reinterpretation.
    - Zero decision-making: only extracts already-resolved values into runtime structures.
    """
    # 1. Project per-caption decisions onto existing speech-authoritative CaptionPlans
    projected_plans: list[CaptionPlan] = []
    for i, orig_plan in enumerate(plans):
        c_cap = plan.captions[i] if i < len(plan.captions) else None
        if c_cap is not None:
            projected = replace(
                orig_plan,
                treatment_plan=c_cap.treatment,
                motion_style_plan=c_cap.motion,
                primary_span=c_cap.primary_span,
                keyword_spans=c_cap.keyword_spans,
                dynamic_hero_index=c_cap.primary_span[0] if c_cap.primary_span else None,
                resolved_lines=c_cap.resolved_lines,
                resolved_word_styles=c_cap.resolved_word_styles,
                design_intensity=c_cap.design_intensity,
                design_composition=c_cap.design_composition,
            )
        else:
            projected = orig_plan
        projected_plans.append(projected)

    # 2. Project placement plans (linking to projected CaptionPlan identity)
    projected_placements: list[PlacementPlan] = []
    for i, c in enumerate(plan.captions):
        if c.placement is not None:
            target_plan = projected_plans[i] if i < len(projected_plans) else c.placement.caption_plan
            projected_placements.append(replace(c.placement, caption_plan=target_plan))

    # 3. Project typography and visual style
    projected_style = style
    if plan.visual_style is not None:
        from magic_hour_subtitles._3_creative.style.visual_style_plan import apply_visual_style_plan_to_style
        projected_style = apply_visual_style_plan_to_style(projected_style, plan.visual_style)

    typo_updates: dict[str, Any] = {}
    if plan.typography:
        if plan.typography.primary_font_path:
            typo_updates["font_path"] = plan.typography.primary_font_path
        if plan.typography.highlight_font_path:
            typo_updates["editorial_font_path"] = plan.typography.highlight_font_path
        if plan.typography.numeric_font_path:
            typo_updates["numeric_font_path"] = plan.typography.numeric_font_path
        if plan.typography.font_size:
            typo_updates["font_size"] = plan.typography.font_size
        if plan.typography.editorial_scale:
            typo_updates["editorial_scale"] = plan.typography.editorial_scale
    if typo_updates:
        projected_style = replace(projected_style, **typo_updates)

    return projected_plans, projected_placements, projected_style



def finalize_creative_plan(draft, *, states, plans, style, layout, video_info,
                           source_video, composition=None, safety=None, compositor=None, visual_style=None,
                           speech_provenance=None):
    """Seal the one canonical contract after deterministic Layer 4 approval.

    Compilation produces a draft. All adaptation/measurement remains upstream
    of this boundary. Execution and replay only consume detached approved data.
    """
    from magic_hour_subtitles._0_media.identity import media_sha256
    from magic_hour_subtitles._3_creative.creative_plan_io import (
        _execution_encode, _canonical_json_bytes, compute_plan_fingerprint)
    from magic_hour_subtitles._4_layout.temporal import normalise_timeline
    if draft.execution_payload is not None:
        raise ValueError("CreativePlan is already finalized; compile a new draft to change decisions")
    safety = dict(safety or {})
    if "subject_palette" in safety:
        palette = safety["subject_palette"]
        safety["subject_palette"] = {key: palette[key] for key in
            ("source", "status", "accent", "applied_to_states", "fallback_reason") if key in palette}
    from magic_hour_subtitles._4_layout.layout import approve_execution_geometry
    style = replace(style, visual_style_plan=visual_style or style.visual_style_plan)
    from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG
    template = TEMPLATE_CATALOG.get(draft.template_id) if draft.template_id else None
    states, geometry = approve_execution_geometry(
        states, plans, video_info, style, layout,
        fit_rest_only=template is not None and (template.anchor_word_grammar
                                                or template.isolated_word_grammar
                                                or template.stressed_headline_grammar),
        # Background-card templates place their cards from VEED's measured geometry.
        placed_by_template=template is not None and template.background_card is not None)
    safety["approved_geometry"] = geometry
    source_hash = media_sha256(source_video)
    compositor = dict(compositor or {}, strict_execution=True)
    execution = dict(version=1, template_id=draft.template_id,
        template_revision=draft.template_revision, source_sha256=source_hash,
        caption_mode="manual" if draft.template_id else "auto",
        execution_style=style, execution_layout=layout, execution_video_info=video_info,
        execution_composition=composition, approved_states=tuple(normalise_timeline(states, video_info.duration)),
        execution_safety=safety, execution_compositor=compositor or {})
    typography, _ = _resolve_typography_plan(getattr(style.font_pair, "key", style.font_pair), style)
    captions = tuple(replace(c, treatment=plans[i].treatment_plan,
                             motion=plans[i].motion_style_plan,
                             placement=(replace(c.placement, caption_plan=plans[i]) if c.placement else None))
                     for i, c in enumerate(draft.captions))
    final = replace(draft, captions=captions, typography=typography,
        visual_style=style.visual_style_plan or draft.visual_style,
        source_sha256=source_hash, execution_payload=_canonical_json_bytes(_execution_encode(execution)),
        provenance=replace(draft.provenance, diagnostics={
            "caption_mode": execution["caption_mode"],
            "cut_timestamps": safety.get("cut_tail_trimming", {}).get("cut_timestamps", []),
            "finalized_by": "deterministic-layout-safety",
            **({"speech": dict(speech_provenance)} if speech_provenance is not None else {})}))
    errors = validate_creative_plan(final)
    if errors:
        raise ValueError("Execution finalization failed: " + "; ".join(errors))
    return replace(final, final_fingerprint=compute_plan_fingerprint(final))
