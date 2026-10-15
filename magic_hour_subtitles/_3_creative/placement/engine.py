"""Opt-in placement orchestration over existing speech, evidence and Layer 4."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Callable, Sequence

from magic_hour_subtitles.core.models import CaptionPlan, PlacementPlan
from .candidates import CandidateConfig, generate_placement_candidates
from .compatibility import measure_legacy_placement
from .constraints import ConstraintEngine
from .intent import resolve_placement_intent
from .scene import build_placement_scenes
from .scoring import CandidateScorer, FeatureExtractor
from .temporal import TemporalConfig, TemporalOptimizer


class PlacementFailure(ValueError):
    """No candidate can pass mandatory safety; rendering must not proceed."""

    def __init__(self, message, *, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


@dataclass(frozen=True)
class PlacementResult:
    placement_plans: tuple[PlacementPlan, ...]
    trajectory: object
    diagnostics: dict


HARD_VIOLATIONS = frozenset({
    "invalid_geometry", "frame_containment",
    "prohibited_production_region", "unacceptable_face_overlap",
})
ALLOWED_DEGRADATIONS = frozenset({
    "forbidden_occupancy_overlap", "transient_face_overlap",
    "safe_margin_violation", "platform_ui_exclusion",
})


def eligible_candidates(evaluations, *, layout=None, width=None, height=None):
    """3-tier degradation ladder enforcing mandatory hard safety.

    Tier 1: Legal candidates satisfying all constraints and soft preferences.
    Tier 2: Controlled degradation (e.g. minor margin intrusion, transient face overlap,
            forbidden occupancy, platform UI exclusion) preserving safe zones.
    Tier 3: Exhaustive legal candidate search before declaring placement failure.
    Never blindly inject bottom-center if it violates hard safety constraints.
    """
    legal = tuple(e for e in evaluations if e.accepted and e.cost is not None)
    if legal:
        return legal, False

    # Check for candidates free of hard violations
    non_hard = [
        e for e in evaluations
        if not any(code in HARD_VIOLATIONS for code, _ in e.rejections)
    ]
    if not non_hard:
        reasons = sorted({code for e in evaluations for code, _ in e.rejections})
        raise PlacementFailure(f"No legal placement: no candidate satisfies hard safety constraints: {', '.join(reasons)}")

    # Tier 2: Controlled degradation
    tier2 = [
        e for e in non_hard
        if {code for code, _ in e.rejections}.issubset(ALLOWED_DEGRADATIONS)
    ]
    pool = tier2 if tier2 else non_hard

    def degradation_rank(e):
        codes = {code for code, _ in e.rejections}
        # Exact parity with legacy occupancy escape if only forbidden occupancy
        if codes == {"forbidden_occupancy_overlap"} and e.occupancy_severity is not None:
            return (0, e.occupancy_severity[0], e.occupancy_severity[1], e.candidate.candidate_id)

        occ_cost = e.occupancy_severity[1] if e.occupancy_severity else 0.0
        face_cost = dict(e.features).get("face_weighted_overlap", 0.0)

        margin_intr = 0.0
        if layout and width and height:
            bbox = e.candidate.visual_bbox
            intr_x = max(0.0, float(layout.margin_x - bbox[0]), float(bbox[2] - (width - layout.margin_x)))
            intr_y = max(0.0, float(layout.margin_y - bbox[1]), float(bbox[3] - (height - layout.margin_y)))
            margin_intr = max(intr_x, intr_y)

        ui_penalty = 0.5 if "platform_ui_exclusion" in codes else 0.0
        return (1, len(codes), occ_cost + face_cost + margin_intr / 100.0 + ui_penalty, e.candidate.candidate_id)

    best = min(pool, key=degradation_rank)
    return (best,), True


def plan_spatiotemporal(
    plans: Sequence[CaptionPlan], analysis, engine, *, context=None,
    selector: str = 'temporal', experimental_portrait_candidates: bool = True,
    candidate_config: CandidateConfig | None = None,
    temporal_config: TemporalConfig | None = None,
    creative_proposals=(),
    finalize: Callable[[PlacementPlan], PlacementPlan] | None = None,
) -> PlacementResult:
    """Measure/evaluate/select without acquiring evidence or invoking a renderer.

    Finalization is bounded: all candidates are finalized and revalidated once
    before selection, then the selected result is remeasured immediately before
    returning. A failed final validation is a placement failure, never a hidden
    fixed-position fallback. Rejected candidates retain absent optimization cost.
    """
    started = perf_counter()
    creative_proposals = tuple(creative_proposals)
    scenes = build_placement_scenes(plans, analysis)
    intent = resolve_placement_intent(context)
    config = candidate_config or CandidateConfig(
        experimental_portrait_candidates=experimental_portrait_candidates,
    )
    constraints = ConstraintEngine(
        engine.layout, experimental_portrait_candidates=config.experimental_portrait_candidates,
    )
    extractor, scorer = FeatureExtractor(), CandidateScorer()
    groups, records, degraded_indices = [], [], []
    for index, (plan, scene) in enumerate(zip(plans, scenes)):
        segment_started = perf_counter()
        candidates = generate_placement_candidates(
            plan, scene, engine, config=config, creative_proposals=creative_proposals,
        )
        evaluations, candidate_records = [], []
        for original in candidates:
            measured = original
            initial_evaluation = constraints.evaluate(original, scene)
            if finalize is not None:
                placed = finalize(PlacementPlan(plan, original.placement))
                measured = measure_legacy_placement(
                    plan, placed.placement, engine, candidate_id=original.candidate_id,
                    source=original.source, geometry_revision=original.geometry_revision,
                )
                if measured != original:
                    measured = measure_legacy_placement(
                        plan, placed.placement, engine, candidate_id=original.candidate_id,
                        source=original.source, geometry_revision=original.geometry_revision + ':final',
                    )
            evaluation = constraints.evaluate(measured, scene)
            observations = extractor.extract(measured, scene, intent, occupancy=evaluation)
            evaluation = scorer.score(evaluation, observations, intent)
            evaluations.append(evaluation)
            candidate_records.append({
                **evaluation.to_dict(),
                'observations': [asdict(o) for o in observations],
                'initial_rejections': list(initial_evaluation.rejections),
                'geometry_changed': measured != original,
                'final_revalidation': 'passed' if evaluation.accepted else 'rejected',
            })
        try:
            eligible, degraded = eligible_candidates(
                evaluations, layout=engine.layout, width=engine.video.width, height=engine.video.height,
            )
        except PlacementFailure as exc:
            raise PlacementFailure(f'Caption {index}: {exc}', diagnostics={
                'caption_index': index, 'scene': scene.to_dict(),
                'candidates': candidate_records, 'preceding_segments': records,
            }) from exc
        # The optimizer filters rejected nodes itself, but needs their identity
        # to distinguish an immediate safety escape from an ordinary switch.
        groups.append(eligible if degraded else tuple(evaluations))
        if degraded:
            degraded_indices.append(index)
        fallback_reason = None
        if degraded:
            sel_codes = {code for code, _ in eligible[0].rejections}
            if sel_codes == {'forbidden_occupancy_overlap'}:
                fallback_reason = 'all_candidates_forbidden_degraded'
            else:
                fallback_reason = f"degraded_{'_'.join(sorted(sel_codes))}"
        records.append({
            'scene': scene.to_dict(), 'intent': intent.to_dict(),
            'candidates': candidate_records, 'candidate_count': len(candidates),
            'rejected_count': sum(not e.accepted for e in evaluations),
            'degraded': degraded,
            'fallback_reason': fallback_reason,
            'runtime_seconds': perf_counter() - segment_started,
        })
    trajectory = TemporalOptimizer(temporal_config or TemporalConfig()).optimize(
        groups, scenes, [intent] * len(scenes), method=selector,
        degraded_indices=degraded_indices,
    )
    placements = []
    for index, (plan, scene, selected) in enumerate(zip(plans, scenes, trajectory.selections)):
        candidate = selected.candidate
        checked = measure_legacy_placement(
            plan, candidate.placement, engine, candidate_id=candidate.candidate_id,
            source=candidate.source, geometry_revision=candidate.geometry_revision,
        )
        final_check = constraints.evaluate(checked, scene)
        is_degraded = index in degraded_indices
        if checked != candidate or (
            not final_check.accepted and not (
                is_degraded and not any(code in HARD_VIOLATIONS for code, _ in final_check.rejections)
            )
        ):
            raise PlacementFailure(f'Final geometry approval invalidated for caption {index}')
        previous = trajectory.selections[index - 1].candidate if index else None
        final_revalidation = 'passed' if final_check.accepted else (
            'occupancy_degraded' if {code for code, _ in final_check.rejections} == {'forbidden_occupancy_overlap'}
            else 'degraded'
        )
        records[index].update(
            selected_candidate=candidate.candidate_id,
            selected_source=candidate.source,
            previous_candidate=previous.candidate_id if previous else None,
            transition_cost=trajectory.transition_costs[index],
            switch_reason=trajectory.switch_reasons[index],
            final_revalidation=final_revalidation,
        )
        placements.append(PlacementPlan(
            plan, candidate.placement,
            scores={e.candidate.candidate_id: e.cost for e in groups[index] if e.cost is not None},
            display_start=scene.display_start, display_end=scene.display_end,
            degraded=is_degraded, fallback_reason=records[index]['fallback_reason'],
            change_reason=trajectory.switch_reasons[index],
            previous_anchor=previous.placement.name if previous else '',
            persistent_anchor=candidate.placement.name,
            candidate_anchors=tuple(e.candidate.candidate_id for e in groups[index]),
            occupancy_evaluated_candidate_count=len(records[index]['candidates']),
            occupancy_hard_excluded_candidates=tuple(
                e['candidate']['candidate_id'] for e in records[index]['candidates']
                if any(code == 'forbidden_occupancy_overlap' for code, _ in e['rejections'])
            ),
            occupancy_affected=is_degraded,
        ))

    return PlacementResult(tuple(placements), trajectory, {
        'schema_version': 'spatiotemporal.v1', 'selector': selector,
        'segments': records, 'runtime_seconds': perf_counter() - started,
        'requested_engine': 'spatiotemporal', 'effective_engine': 'spatiotemporal',
        'fallback_reason': None,
    })
