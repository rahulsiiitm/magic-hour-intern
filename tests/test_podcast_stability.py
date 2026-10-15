"""V1 is opt-in; legacy policy expectations remain in test_podcast_placement."""
from dataclasses import replace

import pytest

from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import StyleConfig, VideoInfo, LayoutConfig
from magic_hour_subtitles._3_creative.placement.podcast_placement import (
    BOTTOM_CENTER_SAFE, LEFT_MIDDLE, RIGHT_MIDDLE, PodcastPlacementPlanner,
    PodcastStabilityConfig, select_stable_anchor,
)
from test_podcast_placement import _make_frame_analysis, _make_plan


def metrics(left, right, unsafe=False):
    return {LEFT_MIDDLE: dict(score=left, risk=left, unsafe=unsafe),
            RIGHT_MIDDLE: dict(score=right, risk=right, unsafe=False)}


@pytest.mark.parametrize("held,left,right,unsafe,expected,reason", [
    (5,.10,.05,False,LEFT_MIDDLE,"insufficient_improvement"),
    (5,.24,0,False,RIGHT_MIDDLE,"meaningful_improvement"),
    (1,.24,0,False,LEFT_MIDDLE,"minimum_hold"),
    (.1,.8,0,True,RIGHT_MIDDLE,"unsafe_escape"),
])
def test_hysteresis(held, left, right, unsafe, expected, reason):
    assert select_stable_anchor(metrics(left,right,unsafe), RIGHT_MIDDLE, LEFT_MIDDLE,
                                held, PodcastStabilityConfig()) == (expected,reason)


def test_equivalent_anchors_do_not_oscillate():
    current = LEFT_MIDDLE
    config = PodcastStabilityConfig()
    for i in range(30):
        costs = metrics(.02 if i%2 else .01, .01 if i%2 else .02)
        candidate = min(costs, key=lambda n: costs[n]["score"])
        current, _ = select_stable_anchor(costs, candidate, current, i, config)
        assert current == LEFT_MIDDLE


def test_safe_alternative_bypasses_hold_even_with_higher_weighted_cost():
    costs = metrics(.16,.18,unsafe=True)
    assert select_stable_anchor(costs, RIGHT_MIDDLE, LEFT_MIDDLE, .1, PodcastStabilityConfig()) == (
        RIGHT_MIDDLE,"unsafe_escape")


@pytest.fixture
def planner():
    return PodcastPlacementPlanner(VideoInfo(1280,720,30,30), LayoutConfig(margin_x=60,margin_y=40),
                                   stability=PodcastStabilityConfig())


def test_missing_uncertain_and_stale_detection_fallback(planner):
    plan = _make_plan("Probe caption", 3, 4)
    frame = _make_frame_analysis(3.5, 0, [(.75,.5,.3,.8)])
    for frames in ([], [replace(frame, person_confidence=.1)], [replace(frame,timestamp=0)]):
        placements, decisions = planner.plan_placements([plan], frames)
        assert placements[0].placement.name == BOTTOM_CENTER_SAFE
        assert decisions[0].fallback_reason in ("no_visual_samples", "uncertain_detection")


def test_unsafe_escape_during_hold(planner):
    plans = [_make_plan("Probe caption", 0, 1), _make_plan("Probe caption", 1, 2)]
    frames = [_make_frame_analysis(.5, 0, [(.75,.5,.3,.8)]),
              _make_frame_analysis(1.5, 1, [(.25,.5,.3,.8)])]
    _, decisions = planner.plan_placements(plans,frames)
    assert [d.final_placement for d in decisions] == [LEFT_MIDDLE, RIGHT_MIDDLE]
    assert decisions[1].selection_reason == "unsafe_escape"
    assert decisions[0].shot_id == decisions[1].shot_id


def test_cuts_counted_once_and_not_ahead_of_caption(planner):
    plans = [_make_plan("Probe caption", t,t+1) for t in (0,1,2)]
    frames = [_make_frame_analysis(t,i,[(.75,.5,.3,.8)],scene_cut=i==1)
              for i,t in enumerate((.5,1,1.5,2.5))]
    _, decisions = planner.plan_placements(plans,frames)
    assert [d.shot_id for d in decisions] == [1,2,2]


def test_centered_speaker_uses_safe_side_when_beneficial(planner):
    plan = _make_plan("Probe caption",0,1)
    _, decisions = planner.plan_placements([plan],[_make_frame_analysis(.5,0,[(.5,.5,.2,.9)])])
    assert decisions[0].final_placement in (LEFT_MIDDLE, RIGHT_MIDDLE)
    assert not decisions[0].candidate_metrics[decisions[0].final_placement]["unsafe"]


def test_render_geometry_and_deterministic_pipeline_contract(planner):
    style, layout = resolve_visual_config(planner.video, StyleConfig(style_v3=True), planner.layout)
    engine = LayoutEngine(planner.video, style, layout)
    plans = [_make_plan("Actual caption geometry for integration",0,2)]
    frames = [_make_frame_analysis(.5,0,[(.75,.5,.3,.8)])]
    placements, decisions = planner.plan_placements(plans,frames,engine)
    assert (placements[0].placement.width,placements[0].placement.height) == engine.measure_dynamic_caption(plans[0])
    assert engine.build_dynamic_states(plans,placements)
    assert planner.plan_placements(plans,frames,engine)[1] == decisions


def test_wide_captions_stay_inside_margins(planner):
    coordinates, _ = planner.v1_metrics([], (1000,100))
    for rect in coordinates.values():
        assert rect.x >= planner.layout.margin_x
        assert rect.x+rect.width <= planner.video.width-planner.layout.margin_x


def test_non_podcast_gate(planner):
    planner.is_podcast = False
    _, decisions = planner.plan_placements([_make_plan("Probe",0,1)], [_make_frame_analysis(.5,0,[(.75,.5,.3,.8)])])
    assert decisions[0].final_placement == BOTTOM_CENTER_SAFE


def test_invalid_config():
    with pytest.raises(ValueError):
        PodcastStabilityConfig(min_hold_seconds=-1)


def test_uncertain_composition_keeps_observed_safe_anchor(planner):
    plans = [_make_plan("Probe", 0, 1), _make_plan("Probe", 1, 2), _make_plan("Probe",2,3)]
    frames = [_make_frame_analysis(.5,0,[(.75,.5,.3,.8)]),
              _make_frame_analysis(1.25,1,[(.75,.5,.3,.8)]),
              _make_frame_analysis(1.75,2,[(.72,.5,.18,.8),(.92,.5,.1,.8)]),
              _make_frame_analysis(2.5,3,[(.75,.5,.3,.8)])]
    _, decisions = planner.plan_placements(plans,frames)
    assert [d.final_placement for d in decisions] == [LEFT_MIDDLE]*3
    assert decisions[1].selection_reason == "uncertain_composition_retained"


def test_missing_after_safe_placement_falls_back(planner):
    plans = [_make_plan("Probe",0,1), _make_plan("Probe",1,2)]
    frames = [_make_frame_analysis(.5,0,[(.75,.5,.3,.8)]), _make_frame_analysis(1.5,1,[])]
    _, decisions = planner.plan_placements(plans,frames)
    assert [d.final_placement for d in decisions] == [LEFT_MIDDLE,BOTTOM_CENTER_SAFE]
