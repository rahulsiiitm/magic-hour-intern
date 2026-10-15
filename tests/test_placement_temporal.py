"""Temporal selection over fixed synthetic measured candidates, without media IO."""

from dataclasses import FrozenInstanceError, replace
from contextlib import ExitStack
from itertools import product
import json
import random
from unittest.mock import patch

import pytest

from magic_hour_subtitles._1_understanding.analysis_bundle import AnalysisBundle
from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisManifest
from magic_hour_subtitles._1_understanding.occupancy.track import EMPTY_TRACK
from magic_hour_subtitles._3_creative.placement.contracts import (
    CandidateEvaluation, PlacementCandidate, PlacementIntent, PlacementScene,
)
from magic_hour_subtitles._3_creative.placement.temporal import PlacementTrajectory, TemporalConfig, TemporalOptimizer
from magic_hour_subtitles.core.models import Placement


def evaluated(identity, cost, *, x=None, y=60, rejected=False):
    x = (10 if identity.endswith("a") else 70) if x is None else x
    candidate = PlacementCandidate(identity, "fixture", Placement("middle", x, y, 20, 10),
                                   (x, y, x + 20, y + 10), "geometry.v1")
    return CandidateEvaluation(candidate, (("forbidden_occupancy_overlap", "fixture"),) if rejected else (),
                               cost=None if rejected else cost,
                               occupancy_severity=(1., .5) if rejected else None)


def context(count, *, cuts=(), inside=(), stability=.7):
    manifest = AnalysisManifest("analysis-manifest.v1", "frame-analysis-npz.v1", "fixture", 1,
                                100, 100, float(max(count, 1)), 30., (), (), ())
    bundle = AnalysisBundle("analysis-bundle.v1", manifest, (), EMPTY_TRACK, ())
    scenes = tuple(PlacementScene(i, float(i), float(i + 1), bundle, cut_before=i in cuts,
                                 cuts_within=(i + .5,) if i in inside else ()) for i in range(count))
    return scenes, (PlacementIntent(stability_preference=stability),) * count


def ids(trajectory):
    return tuple(selection.candidate.candidate_id for selection in trajectory.selections)


@pytest.mark.parametrize("method", ["greedy", "temporal"])
def test_tiny_improvements_do_not_create_oscillation(method):
    groups = tuple((evaluated("a", 0 if i % 2 == 0 else .01),
                    evaluated("b", .01 if i % 2 == 0 else 0)) for i in range(8))
    result = TemporalOptimizer().optimize(groups, *context(8), method=method)
    assert len(set(ids(result))) == 1
    assert all(reason == "stable" for reason in result.switch_reasons[1:])


def test_lookahead_avoids_short_lived_locally_best_position():
    groups = ((evaluated("a", 0.), evaluated("b", .1)),
              (evaluated("a", None, rejected=True), evaluated("b", 0.)),
              (evaluated("a", None, rejected=True), evaluated("b", 0.)))
    optimizer = TemporalOptimizer()
    greedy = optimizer.optimize(groups, *context(3), method="greedy")
    temporal = optimizer.optimize(groups, *context(3))
    assert ids(greedy) == ("a", "b", "b")
    assert ids(temporal) == ("b", "b", "b")
    assert temporal.total_cost < greedy.total_cost


@pytest.mark.parametrize("method", ["greedy", "temporal"])
def test_immediate_unsafe_escape_has_no_hold_protection(method):
    groups = ((evaluated("a", 0.),),
              (evaluated("a", None, rejected=True), evaluated("b", 10.)))
    trajectory = TemporalOptimizer(TemporalConfig(switch_penalty=100.)).optimize(
        groups, *context(2), method=method)
    assert ids(trajectory) == ("a", "b")
    assert trajectory.switch_reasons[1] == "safety_escape"
    assert all(evaluation.accepted for evaluation in trajectory.selections)


def test_cut_between_segments_relaxes_switch_cost():
    groups = ((evaluated("a", 0.),), (evaluated("a", .2), evaluated("b", 0.)))
    optimizer = TemporalOptimizer()
    same_shot = optimizer.optimize(groups, *context(2), method="greedy")
    cut = optimizer.optimize(groups, *context(2, cuts=(1,)), method="greedy")
    assert ids(same_shot) == ("a", "a")
    assert ids(cut) == ("a", "b")
    assert cut.switch_reasons[1] == "cut_switch"
    scenes, intents = context(2)
    ordinary = optimizer.transition_cost(groups[0][0].candidate, groups[1][1].candidate, scenes[1], intents[1])
    assert cut.transition_costs[1] == ordinary * optimizer.config.cut_relaxation


@pytest.mark.parametrize("method", ["greedy", "temporal"])
def test_cut_during_visible_block_does_not_create_move_or_relax_boundary(method):
    groups = ((evaluated("a", 0.),), (evaluated("a", .2), evaluated("b", 0.)))
    optimizer = TemporalOptimizer()
    ordinary = optimizer.optimize(groups, *context(2), method=method)
    inside = optimizer.optimize(groups, *context(2, inside=(0, 1)), method=method)
    assert ids(inside) == ids(ordinary) == ("a", "a")
    assert inside.transition_costs == ordinary.transition_costs
    assert len(inside.selections) == 2
    assert inside.selections[0] is groups[0][0]


def test_same_identity_with_changed_geometry_pays_movement_cost():
    groups = ((evaluated("a", 0., x=10),), (evaluated("a", 0., x=70),))
    trajectory = TemporalOptimizer().optimize(groups, *context(2))
    assert ids(trajectory) == ("a", "a")
    assert trajectory.transition_costs[1] == pytest.approx(.35 * .6 * 1.2)
    assert trajectory.switch_reasons[1] == "geometry_changed"


def test_switch_identity_cost_is_independent_of_spatial_movement():
    scenes, intents = context(2)
    optimizer = TemporalOptimizer()
    a, b = evaluated("a", 0., x=10), evaluated("b", 0., x=10)
    assert optimizer.transition_cost(a.candidate, b.candidate, scenes[1], intents[1]) == pytest.approx(.12 * 1.2)


def test_relationship_continuity_is_a_separate_transition_contribution():
    scenes, intents = context(2)
    a, b = evaluated("relational:subject-left", 0., x=10), evaluated("relational:subject-right", 0., x=10)
    optimizer = TemporalOptimizer()
    assert optimizer.transition_cost(a.candidate, b.candidate, scenes[1], intents[1]) == pytest.approx((.12 + .06) * 1.2)
    shifted = evaluated("relational:subject-left", 0., x=20)
    assert optimizer.transition_cost(a.candidate, shifted.candidate, scenes[1], intents[1]) == pytest.approx(.35 * .1 * 1.2)


def test_stability_preference_changes_transition_only():
    groups = ((evaluated("a", 0.),), (evaluated("b", .2),))
    low = TemporalOptimizer().optimize(groups, *context(2, stability=0))
    high = TemporalOptimizer().optimize(groups, *context(2, stability=1))
    assert high.transition_costs[1] == 3 * low.transition_costs[1]
    assert high.selections == low.selections
    assert high.selections[1].cost == .2


@pytest.mark.parametrize("method", ["greedy", "temporal"])
def test_stable_id_order_breaks_exact_ties_independently_of_input_order(method):
    groups = tuple((evaluated("b", 0., x=10), evaluated("a", 0., x=10)) for _ in range(4))
    optimizer = TemporalOptimizer()
    first = optimizer.optimize(groups, *context(4), method=method)
    reverse = optimizer.optimize(tuple(tuple(reversed(g)) for g in groups), *context(4), method=method)
    assert ids(first) == ids(reverse) == ("a",) * 4
    assert first.to_json() == reverse.to_json()


def test_dp_matches_exhaustive_sequence_search():
    groups = ((evaluated("a", .06), evaluated("b", 0.)),
              (evaluated("a", 0.), evaluated("b", .9)),
              (evaluated("a", .4), evaluated("b", 0.)),
              (evaluated("a", .1), evaluated("b", .2)))
    scenes, intents = context(4, cuts=(2,))
    optimizer = TemporalOptimizer(TemporalConfig(window_size=2))
    path_costs = []
    for sequence in product(*groups):
        cost = sum(evaluation.cost for evaluation in sequence)
        cost += sum(optimizer.transition_cost(sequence[i - 1].candidate, sequence[i].candidate,
                                               scenes[i], intents[i]) for i in range(1, len(sequence)))
        path_costs.append((cost, sequence))
    expected_cost, expected_sequence = min(path_costs, key=lambda item: item[0])
    result = optimizer.optimize(groups, scenes, intents)
    assert result.selections == expected_sequence
    assert result.total_cost == pytest.approx(expected_cost)


@pytest.mark.parametrize("window", [1, 2, 4, 16, 31, 32, 100])
def test_window_seams_equal_full_sequence_reference(window):
    rng = random.Random(407)
    groups = tuple(tuple(evaluated(name, rng.random(), x=x) for name, x in (("a", 10), ("b", 40), ("c", 70)))
                   for _ in range(65))
    scenes, intents = context(65, cuts=(15, 16, 32, 47))
    full = TemporalOptimizer(TemporalConfig(window_size=1000)).optimize(groups, scenes, intents)
    windowed = TemporalOptimizer(TemporalConfig(window_size=window)).optimize(groups, scenes, intents)
    assert windowed.selections == full.selections
    assert windowed.total_cost == full.total_cost
    assert windowed.transition_costs == full.transition_costs


def test_explicit_occupancy_degraded_state_preserves_rejection_and_absent_cost():
    degraded = evaluated("b", None, rejected=True)
    groups = ((evaluated("a", 0.),), (degraded,), (evaluated("b", .2),))
    result = TemporalOptimizer().optimize(groups, *context(3), degraded_indices=[1])
    assert result.selections[1] is degraded
    assert not result.selections[1].accepted
    assert result.selections[1].cost is None
    assert result.degraded == (False, True, False)
    assert result.switch_reasons[1] == "all_candidates_forbidden_degraded"
    assert result.total_cost == .2 + sum(result.transition_costs)


@pytest.mark.parametrize("bad_group", [
    (evaluated("a", None, rejected=True), evaluated("b", None, rejected=True)),
    (replace(evaluated("a", None, rejected=True), rejections=(("frame_containment", "unsafe"),)),),
    (replace(evaluated("a", None, rejected=True), occupancy_severity=None),),
    (evaluated("a", 0.),),
])
def test_degraded_permission_cannot_relax_other_safety_or_select_fallback(bad_group):
    with pytest.raises(ValueError):
        TemporalOptimizer().optimize((bad_group,), *context(1), degraded_indices=(0,))


def test_rejected_and_unscored_states_are_excluded_from_normal_optimization():
    safe = evaluated("c", 1.)
    groups = ((evaluated("a", None, rejected=True), evaluated("b", None), safe),)
    assert TemporalOptimizer().optimize(groups, *context(1)).selections == (safe,)
    with pytest.raises(ValueError, match="no accepted scored"):
        TemporalOptimizer().optimize((groups[0][:2],), *context(1))


def test_trajectory_metadata_is_frozen_defensive_and_serializable():
    ev = evaluated("a", 0.)
    selections, indices, transitions, reasons, flags = [ev], [0], [0.], ["initial_selection"], [False]
    trajectory = PlacementTrajectory(selections, indices, transitions, reasons, flags, "temporal", 0., "v1")
    for collection in (selections, indices, transitions, reasons, flags):
        collection.clear()
    assert trajectory.selections == (ev,)
    assert trajectory.caption_indices == (0,)
    with pytest.raises(FrozenInstanceError):
        trajectory.total_cost = 1.
    serialized = json.loads(trajectory.to_json())
    assert serialized["segments"][0]["evaluation"]["candidate"]["candidate_id"] == "a"
    assert trajectory.to_json() == trajectory.to_json()


@pytest.mark.parametrize("field,value", [("window_size", 0), ("window_size", True), ("window_size", 1.5),
    ("movement_weight", float("nan")), ("switch_penalty", float("inf")),
    ("relationship_switch_penalty", -1.), ("cut_relaxation", -.1), ("cut_relaxation", 1.1),
    ("cut_relaxation", True), ("version", "")])
def test_config_validation(field, value):
    with pytest.raises(ValueError):
        TemporalConfig(**{field: value})


def test_sequence_validation_and_empty_sequence():
    optimizer = TemporalOptimizer()
    scenes, intents = context(2)
    a = evaluated("a", 0.)
    with pytest.raises(ValueError, match="equal lengths"):
        optimizer.optimize(((a,),), scenes, intents)
    with pytest.raises(ValueError, match="unique within segment"):
        optimizer.optimize(((a, a),), scenes[:1], intents[:1])
    with pytest.raises(ValueError, match="ordered"):
        optimizer.optimize(((a,), (a,)), tuple(reversed(scenes)), intents)
    with pytest.raises(ValueError, match="ordered"):
        optimizer.optimize(((a,), (a,)), (scenes[0], replace(scenes[1], display_start=.9)), intents)
    for indices in ((True,), (-1,), (1,), (0, 0)):
        with pytest.raises(ValueError):
            optimizer.optimize(((a,),), scenes[:1], intents[:1], degraded_indices=indices)
    assert optimizer.optimize((), (), ()).selections == ()
    with pytest.raises(ValueError, match="method"):
        optimizer.optimize((), (), (), method="random")


def test_inputs_and_evidence_references_are_preserved():
    scenes, intents = context(3)
    groups = tuple((evaluated("a", 0.), evaluated("b", .1)) for _ in range(3))
    original = tuple(tuple(evaluation.to_json() for evaluation in group) for group in groups)
    trajectory = TemporalOptimizer().optimize(groups, scenes, intents)
    assert all(selection is group[0] for selection, group in zip(trajectory.selections, groups))
    assert tuple(tuple(evaluation.to_json() for evaluation in group) for group in groups) == original
    assert all(scene.analysis is scenes[0].analysis for scene in scenes)


@pytest.mark.parametrize("method", ["greedy", "temporal"])
def test_selector_cannot_acquire_evidence_or_invoke_legacy_planners(method):
    forbidden = (
        "cv2.VideoCapture",
        "magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze",
        "magic_hour_subtitles._2_speech.transcription.transcribe",
        "magic_hour_subtitles._1_understanding.analysis_cache.AnalysisCache.write",
        "magic_hour_subtitles._1_understanding.content_classification.HeuristicTranscriptGenreClassifier.classify",
        "magic_hour_subtitles._3_creative.placement.placement.PlacementPlanner.plan",
    )
    groups = ((evaluated("a", 0.), evaluated("b", .1)),) * 3
    scenes, intents = context(3)
    with ExitStack() as stack:
        spies = [stack.enter_context(patch(target, side_effect=AssertionError(target)))
                 for target in forbidden]
        result = TemporalOptimizer().optimize(groups, scenes, intents, method=method)
        assert len(result.selections) == 3
        for spy in spies:
            spy.assert_not_called()
