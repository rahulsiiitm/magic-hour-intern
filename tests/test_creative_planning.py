"""Contextual planning contract, offline integration, and failure-isolation tests."""
from dataclasses import asdict, replace
import json
from unittest.mock import patch

import pytest

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.models import Caption, LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.creative_planning.contracts import Treatment, VideoDirection, parse_observations
from magic_hour_subtitles.creative_planning.planner import plan_creative
from magic_hour_subtitles.creative_planning.provider import LocalJsonProvider, PlanningUnavailable, _json_object
from magic_hour_subtitles.creative_planning.rendering import apply_treatments
from magic_hour_subtitles.creative_planning.runtime import fixed_placements, run_contextual_planning


DIRECTION = dict(fonts=["manrope_extra_bold", "italianno_regular"], palette=["#FFFFFF", "#EADC52"], mood="reflective")


def proposal(index=0, **changes):
    return dict(caption_id=index, emphasis=[2], lines=[dict(
        word_start=0, word_end=3, primary_font="manrope_extra_bold", keyword_font="italianno_regular",
        primary_color="#FFFFFF", keyword_color="#EADC52", primary_scale=1.0, keyword_scale=1.2,
        alignment="center")], anchor="center", uppercase=False, animation="subtle",
        reason="Emphasize the conclusion", evidence=[], **changes)


@pytest.fixture
def setup(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"offline fixture identity")
    video = VideoInfo(1280, 720, 30, 5)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig(position="center"))
    plans = analyze_captions([Caption([Word(t, start+i*.4, start+(i+1)*.4) for i, t in enumerate(text.split())])
                              for start, text in [(0, "anything is possible"), (2, "remember this feeling")]])
    placements = fixed_placements(plans, video, style, layout)
    states = LayoutEngine(video, style, layout).build_dynamic_states(plans, placements)
    config = PipelineConfig(source, tmp_path / "out.mp4", style, layout, ai_creative=True, ai_vision=False)
    return config, source, video, plans, states, placements, style, layout


@pytest.mark.parametrize("field,value", [
    ("caption_id", -1), ("caption_id", True), ("emphasis", [1, 0]), ("emphasis", [9]),
    ("primary_font", "invented"), ("keyword_color", "red"), ("keyword_color", "#000000"),
    ("primary_scale", float("nan")), ("keyword_scale", 99), ("anchor", "upper"), ("uppercase", "yes"),
    ("animation", "execute"), ("evidence", [99]),
])
def test_reject_invalid_model_fields(setup, field, value):
    raw = proposal()
    if field in raw["lines"][0]:
        raw["lines"][0][field] = value
    else:
        raw[field] = value
    with pytest.raises((ValueError, TypeError)):
        Treatment.parse(raw, setup[3], VideoDirection.parse(DIRECTION), set())


def test_visual_regions_require_real_frame_and_valid_coordinates():
    samples = [{"timestamp": 1.5}]
    raw = {"observations": [{"frame_id": 0, "description": "face", "protected_regions": [[.2,.1,.4,.3]]}]}
    assert parse_observations(raw, samples)[0]["timestamp"] == 1.5
    raw["observations"][0]["protected_regions"] = [[.4, .1, .2, .3]]
    with pytest.raises(ValueError):
        parse_observations(raw, samples)


class OfflineProvider:
    vision_model = "fixture-vlm"
    events = []
    def request(self, stage, instruction, payload, images=()):
        if stage == "direction":
            return DIRECTION
        if stage in ("captions", "repair"):
            return {"treatments": [proposal(i) for i in payload["target_ids"]]}
        if stage == "review":
            return {"flagged": [0]}
        return {"observations": []}


def test_batch_validation_keeps_valid_caption(setup):
    class Mixed(OfflineProvider):
        def request(self, stage, instruction, payload, images=()):
            if stage == "captions":
                bad = proposal(1)
                bad["emphasis"] = [999]
                return {"treatments": [proposal(), bad]}
            return super().request(stage, instruction, payload, images)
    result, report = plan_creative(Mixed(), setup[3], setup[2], allowed_anchors=["center"])
    assert set(result) == {0}
    assert report["fallback_count"] == 1
    assert report["rejected"]


def test_runtime_applies_and_replays_without_network(setup):
    with patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider", return_value=OfflineProvider()):
        states, placements, report = run_contextual_planning(*setup)
    assert report["status"] == "applied"
    assert report["validation"]["applied"]
    assert any(s.visual_style is not None for s in states)
    path = setup[0].output_video.parent / "out.creative" / "plan.json"
    config = replace(setup[0], creative_plan=path)
    with patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider", side_effect=AssertionError("No model in replay")):
        replay, _, replay_report = run_contextual_planning(config, *setup[1:])
    assert replay == states
    assert replay_report["status"] == "applied"
    setup[1].write_bytes(b"different source")
    fallback, _, report = run_contextual_planning(config, *setup[1:])
    assert report["status"] == "fallback"
    assert fallback is setup[4]


def test_missing_local_model_preserves_baseline(setup):
    with patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider") as provider:
        provider.return_value.vision_model = "fixture"
        provider.return_value.events = []
        provider.return_value.request.side_effect = PlanningUnavailable("Local text model unavailable")
        states, placements, report = run_contextual_planning(*setup)
    assert states is setup[4] and placements is setup[5]
    assert report["status"] == "fallback"


def test_placement_and_visual_conflicts_retain_baseline(setup):
    _, _, video, plans, states, placements, style, layout = setup
    raw = proposal()
    raw["anchor"] = "LEFT_MIDDLE"
    treatment = Treatment.parse(raw, plans, VideoDirection.parse(DIRECTION), set())
    output, _, report = apply_treatments(plans, {0:treatment}, states, placements, video, style, layout)
    assert report["applied"] == [0]
    assert output != states
    treatment = replace(treatment, anchor="center")
    output, _, report = apply_treatments(plans, {0:treatment}, states, placements, video, style, layout,
                                        observations=[dict(timestamp=.5, protected_regions=[[0,0,1,1]])])
    assert output == states and not report["applied"]


def test_one_review_and_one_repair(setup):
    calls = []
    class Reviewer(OfflineProvider):
        def request(self, stage, instruction, payload, images=()):
            calls.append(stage)
            return super().request(stage, instruction, payload, images)
    config = replace(setup[0], ai_review=True)
    with patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider", return_value=Reviewer()), \
         patch("magic_hour_subtitles.creative_planning.runtime.review_frames", return_value=(["data:image/jpeg;base64,test"], [0])):
        _, _, report = run_contextual_planning(config, *setup[1:])
    assert calls.count("review") == 1 and calls.count("repair") == 1
    assert report["review"]["flagged"] == [0]


def test_local_provider_extracts_json_and_replays_cache(tmp_path):
    provider = LocalJsonProvider(tmp_path, model="fixture-local")
    payload = {"fonts": {key: key for key in DIRECTION["fonts"]}}
    with patch.object(provider, "_generate_text", return_value="```json\n" + json.dumps(DIRECTION) + "\n```") as generate:
        assert provider.request("direction", "JSON", payload) == DIRECTION
        assert generate.call_count == 1
    replay = LocalJsonProvider(tmp_path, model="fixture-local")
    with patch.object(replay, "_generate_text", side_effect=AssertionError("cache must avoid inference")):
        assert replay.request("direction", "JSON", payload) == DIRECTION
    assert _json_object("preface {\"ok\": true} trailing") == {"ok": True}


def test_local_direction_is_bounded_to_available_unique_choices(tmp_path):
    raw = {"fonts": ["a", "missing", "b", "a", "c", "d"],
           "palette": ["#FFFFFF", "#EADC52", "#FFFFFF", "#FF0000", "#00FF00", "#0000FF"],
           "mood": "clear"}
    provider = LocalJsonProvider(tmp_path, model="fixture-local")
    payload = {"fonts": {key: key for key in "abcd"}}
    with patch.object(provider, "_generate_text", return_value=json.dumps(raw)):
        result = provider.request("direction", "JSON", payload)
    assert result["fonts"] == ["a", "b", "c"]
    assert result["palette"] == ["#FFFFFF", "#EADC52", "#FF0000", "#00FF00"]


def test_local_treatment_repairs_only_bounded_enum_fields(tmp_path):
    row = proposal()
    row["lines"][0].update(primary_color="", keyword_color="", alignment="CENTER")
    row.update(evidence=["2"])
    raw = {"treatments": [row]}
    payload = {"direction": DIRECTION, "allowed_anchors": ["center"], "observations": [{"frame_id": 2}]}
    provider = LocalJsonProvider(tmp_path, model="fixture-local")
    with patch.object(provider, "_generate_text", return_value=json.dumps(raw)):
        result = provider.request("captions", "JSON", payload)
    row = result["treatments"][0]
    assert row["lines"][0]["primary_color"] == "#FFFFFF" and row["lines"][0]["keyword_color"] == "#EADC52"
    assert row["lines"][0]["alignment"] == "center" and row["anchor"] == "center"
    assert row["evidence"] == [2]


def test_normal_pipeline_calls_contextual_path_and_preserves_speech(setup):
    from magic_hour_subtitles.pipeline import run_pipeline
    from magic_hour_subtitles.renderer import SubtitleRenderer
    config, _, video, plans, _, _, _, _ = setup
    words = [w for plan in plans for w in plan.caption.words]
    diagnostics, captured = [], {}
    with patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
         patch("magic_hour_subtitles.pipeline.align_words", side_effect=lambda _, w, **kw:w), \
         patch("magic_hour_subtitles.pipeline.compose", side_effect=lambda **kw:captured.update(kw)), \
         patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider", return_value=OfflineProvider()):
        run_pipeline(config, video_info=video, diagnostics_callback=diagnostics.append)
    report = diagnostics[0].creative_diagnostics["contextual"]
    assert report["status"] == "applied"
    renderer = SubtitleRenderer(video, captured["style"])
    for state in captured["states"]:
        assert renderer.render(state).size == (video.width, video.height)
        for word in state.rendered_words:
            assert word.raw_start in {w.start for w in words}


def test_disabled_pipeline_makes_no_creative_calls(setup):
    from magic_hour_subtitles.pipeline import run_pipeline
    config = replace(setup[0], ai_creative=False)
    words = [w for p in setup[3] for w in p.caption.words]
    with patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
         patch("magic_hour_subtitles.pipeline.align_words", side_effect=lambda _, w, **kw:w), \
         patch("magic_hour_subtitles.pipeline.compose"), \
         patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider") as provider:
        run_pipeline(config, video_info=setup[2])
    provider.assert_not_called()


def test_multiple_font_roles_and_stable_geometry(setup):
    from magic_hour_subtitles.renderer import SubtitleRenderer
    _, _, video, plans, states, placements, style, layout = setup
    first, second = proposal(), proposal(1)
    second["lines"][0]["keyword_font"] = "manrope_extra_bold"
    direction = VideoDirection.parse(DIRECTION)
    treatments = {i:Treatment.parse(p, plans, direction, set()) for i,p in enumerate([first,second])}
    output, _, report = apply_treatments(plans,treatments,states,placements,video,style,layout)
    assert report["applied"] == [0,1]
    assert len({s.visual_style.editorial_font_path for s in output if s.visual_style}) == 2
    positions = {}
    renderer = SubtitleRenderer(video, style)
    for state in output:
        assert renderer.render(state).getbbox() is not None
        for word in state.rendered_words:
            positions.setdefault(word.raw_start,set()).add((word.x,word.y))
            assert word.y_offset == 0
    assert all(len(value) == 1 for value in positions.values())


def test_provider_vision_plain_text_fallback(tmp_path):
    provider = LocalJsonProvider(tmp_path, vision_model="HuggingFaceTB/SmolVLM-256M-Instruct")
    with patch.object(provider, "_generate_vision", return_value="The speaker is holding a gaming laptop."):
        res = provider.request("vision", "instruction", [{"frame_id": 0, "timestamp": 1.2}], ["b64"])
    assert res["observations"][0]["frame_id"] == 0
    assert "gaming laptop" in res["observations"][0]["description"]



def two_lines():
    raw = proposal()
    first = dict(raw["lines"][0], word_end=2, primary_scale=.85, keyword_scale=1.05,
                 primary_color="#EADC52", keyword_color="#FFFFFF", alignment="left")
    second = dict(first, word_start=2, word_end=3, primary_font="italianno_regular",
                  keyword_font="manrope_extra_bold", primary_scale=1.25, keyword_scale=1.5,
                  primary_color="#FFFFFF", keyword_color="#EADC52", alignment="right")
    raw.update(lines=[first, second], emphasis=[1,2])
    return raw


@pytest.mark.parametrize("ranges", [[], [(0,1),(1,2),(2,3)], [(0,1),(2,3)],
                                  [(0,2),(1,3)], [(1,3)], [(0,2)], [(0,4)],
                                  [(2,3),(0,2)], [(0,0),(0,3)], [(False,3)]])
def test_v2_invalid_line_coverage(setup, ranges):
    raw = proposal()
    template = raw["lines"][0]
    raw["lines"] = [dict(template, word_start=a, word_end=b) for a,b in ranges]
    with pytest.raises(ValueError):
        Treatment.parse(raw, setup[3], VideoDirection.parse(DIRECTION), set())


@pytest.mark.parametrize("field,value", [("primary_scale",.64), ("keyword_scale",1.81),
    ("primary_scale",True), ("keyword_scale","1"), ("alignment","justify"),
    ("keyword_font","invented"), ("primary_color","#123456")])
def test_v2_line_validation(setup, field, value):
    raw = two_lines()
    raw["lines"][1][field] = value
    with pytest.raises((ValueError, TypeError)):
        Treatment.parse(raw, setup[3], VideoDirection.parse(DIRECTION), set())


def test_v2_two_line_typography_and_breaks(setup):
    from magic_hour_subtitles.renderer import SubtitleRenderer
    from magic_hour_subtitles.typography import FONT_REGISTRY, measure_word
    _, _, video, plans, states, placements, style, layout = setup
    raw = two_lines()
    treatment = Treatment.parse(raw, plans, VideoDirection.parse(DIRECTION), set())
    output, _, report = apply_treatments(plans, {0:treatment}, states, placements, video, style, layout)
    assert report["applied"] == [0], report
    final = [s for s in output if s.visual_style][-1]
    words = final.rendered_words
    assert words[0].y == words[1].y < words[2].y
    assert [w.resolved_font_path for w in words] == [str(FONT_REGISTRY[k].path) for k in
        ["manrope_extra_bold", "italianno_regular", "manrope_extra_bold"]]
    assert [w.scale for w in words] == [.85,1.05,1.5]
    assert [w.resolved_color for w in words] == ["#EADC52", "#FFFFFF", "#EADC52"]
    assert len({measure_word(final.visual_style,w.text,w.font_role,w.scale,w.resolved_font_path).font.size
                for w in words}) == 3
    assert SubtitleRenderer(video,style).render(final).getbbox()
    assert [(w.raw_start,w.raw_end) for w in words] == [(w.start,w.end) for w in plans[0].caption.words]
    assert [w.text for w in words] == [w.text for w in plans[0].caption.words]


def test_v2_primary_font_differs_between_lines(setup):
    raw = two_lines()
    raw["emphasis"] = []
    treatment = Treatment.parse(raw,setup[3],VideoDirection.parse(DIRECTION),set())
    output, _, report = apply_treatments(setup[3],{0:treatment},setup[4],setup[5],setup[2],setup[6],setup[7])
    assert report["applied"] == [0], report
    words = [s for s in output if s.visual_style][-1].rendered_words
    assert words[0].resolved_font_path != words[-1].resolved_font_path
    assert words[0].scale == .85 and words[-1].scale == 1.25


def test_v2_larger_than_baseline_envelope(setup):
    raw = two_lines()
    treatment = Treatment.parse(raw, setup[3], VideoDirection.parse(DIRECTION), set())
    tiny = [replace(p,placement=replace(p.placement,width=10,height=10)) for p in setup[5]]
    _, placements, report = apply_treatments(setup[3],{0:treatment},setup[4],tiny,setup[2],setup[6],setup[7])
    assert report["applied"] == [0], report
    assert placements[0].placement.width > 10 and placements[0].placement.height > 10


def test_v2_unsafe_geometry_is_per_caption_fallback(setup):
    raw = proposal()
    raw["lines"][0].update(primary_scale=1.5,keyword_scale=1.8)
    treatment = Treatment.parse(raw,setup[3],VideoDirection.parse(DIRECTION),set())
    narrow = replace(setup[7],margin_x=setup[2].width//2-20)
    output, _, report = apply_treatments(setup[3],{0:treatment},setup[4],setup[5],setup[2],setup[6],narrow)
    assert not report["applied"] and output == setup[4]


@pytest.mark.parametrize("anchor", ["top","upper","TOP_CENTER","top-left","upper-center"])
def test_v2_provider_cannot_normalize_top_into_safe_anchor(setup, anchor):
    raw = proposal()
    raw["anchor"] = anchor
    normalized = LocalJsonProvider._constrain_result("captions",{"treatments":[raw]},
        {"direction":DIRECTION,"allowed_anchors":["center"]})
    with pytest.raises(ValueError):
        Treatment.parse(normalized["treatments"][0],setup[3],VideoDirection.parse(DIRECTION),set())


def test_v2_provider_preserves_broken_ranges(setup):
    raw = two_lines()
    raw["lines"][1]["word_start"] = 1
    raw["lines"][0]["primary_font"] = "missing"
    normalized = LocalJsonProvider._constrain_result("captions",{"treatments":[raw]},
        {"direction":DIRECTION,"allowed_anchors":["center"]})["treatments"][0]
    assert normalized["lines"][0]["primary_font"] == DIRECTION["fonts"][0]
    assert normalized["lines"][1]["word_start"] == 1
    with pytest.raises(ValueError):
        Treatment.parse(normalized,setup[3],VideoDirection.parse(DIRECTION),set())


def test_v2_unavailable_direction_font_rejected(setup):
    from magic_hour_subtitles.typography import FONT_REGISTRY
    direction = VideoDirection.parse(DIRECTION)
    with patch.dict(FONT_REGISTRY,{"manrope_extra_bold":replace(FONT_REGISTRY["manrope_extra_bold"],path=setup[1].parent/"missing.ttf")}):
        with pytest.raises(ValueError):
            Treatment.parse(proposal(),setup[3],direction,set())


def test_v2_scene_evidence_and_recent_batch_history(setup):
    payloads = []
    samples = [dict(frame_id=0,timestamp=.5,scene_start=0,scene_end=4,image="fixture"),
               dict(frame_id=1,timestamp=5,scene_start=4,scene_end=20,image="fixture")]
    class Scenes(OfflineProvider):
        def request(self,stage,instruction,payload,images=()):
            if stage == "vision":
                return {"observations":[dict(frame_id=i,description=str(i),protected_regions=[]) for i in range(2)]}
            if stage == "captions":
                payloads.append(payload)
            return super().request(stage,instruction,payload,images)
    plans = [replace(setup[3][0],caption=Caption([Word(w.text,i,i+.8) for w in setup[3][0].caption.words])) for i in range(10)]
    result, _ = plan_creative(Scenes(),plans,replace(setup[2],duration=20),samples=samples,allowed_anchors=["center"])
    assert len(result) == 10
    assert payloads[0]["recent_designs"] == []
    # With BATCH_SIZE=4, batch 1 receives 4 designs from batch 0, and batch 2 receives 8 designs from batches 0 and 1
    assert len(payloads[1]["recent_designs"]) == 4
    assert payloads[1]["recent_designs"][-1]["caption_id"] == 3
    assert len(payloads[2]["recent_designs"]) == 8
    assert payloads[2]["recent_designs"][-1]["caption_id"] == 7
    assert payloads[0]["captions"][0]["scene_observations"][0]["frame_id"] == 0
    assert payloads[1]["captions"][0]["scene_observations"][0]["frame_id"] == 1


def test_v2_scene_collision_uses_entire_scene(setup):
    treatment = Treatment.parse(proposal(),setup[3],VideoDirection.parse(DIRECTION),set())
    observation = dict(timestamp=4,scene_start=0,scene_end=5,protected_regions=[[0,0,1,1]])
    output, _, report = apply_treatments(setup[3],{0:treatment},setup[4],setup[5],setup[2],setup[6],setup[7],observations=[observation])
    assert not report["applied"] and output == setup[4]


def test_v2_renderer_failure_isolated(setup):
    from magic_hour_subtitles.renderer import SubtitleRenderer
    treatment = Treatment.parse(proposal(),setup[3],VideoDirection.parse(DIRECTION),set())
    other = replace(treatment,caption_id=1)
    render = SubtitleRenderer.render
    def fail_first(self,state):
        if state.start < 2:
            raise RuntimeError("fixture render failure")
        return render(self,state)
    with patch.object(SubtitleRenderer,"render",fail_first):
        output, _, report = apply_treatments(setup[3],{0:treatment,1:other},setup[4],setup[5],setup[2],setup[6],setup[7])
    assert report["applied"] == [1]
    assert [s for s in output if s.start < 2] == [s for s in setup[4] if s.start < 2]


def test_v2_replay_rejects_old_version(setup):
    path = setup[1].parent / "old.json"
    path.write_text(json.dumps({"version":"creative-plan-1","fingerprint":"unused"}))
    output, _, report = run_contextual_planning(replace(setup[0],creative_plan=path),*setup[1:])
    assert report["status"] == "fallback" and output is setup[4]


def test_v2_scene_sampling_is_bounded_and_covers_shots(setup):
    from types import SimpleNamespace
    import numpy as np
    from magic_hour_subtitles.creative_planning.context import sample_frames
    class Capture:
        def isOpened(self): return True
        def set(self,*args): pass
        def read(self): return True,np.zeros((20,30,3),dtype=np.uint8)
        def release(self): pass
    cuts = [SimpleNamespace(timestamp=i,scene_cut=True) for i in range(1,40)]
    with patch("cv2.VideoCapture",return_value=Capture()):
        samples = sample_frames("fixture",replace(setup[2],duration=40),cuts)
    assert len(samples) <= 24
    assert len({s["scene_start"] for s in samples}) >= 16
    assert all(s["scene_start"] <= s["timestamp"] < s["scene_end"] for s in samples)


def test_v2_vision_calls_are_bounded_batches(setup):
    batches = []
    class Vision(OfflineProvider):
        def request(self,stage,instruction,payload,images=()):
            if stage == "vision":
                batches.append(payload)
                return {"observations":[dict(frame_id=p["frame_id"],description="scene",protected_regions=[]) for p in payload]}
            return super().request(stage,instruction,payload,images)
    samples = [dict(frame_id=i,timestamp=i,image="fixture") for i in range(24)]
    _, report = plan_creative(Vision(),setup[3],setup[2],samples=samples)
    assert len(batches) == 6 and all(len(batch)==4 for batch in batches)
    assert len(report["observations"]) == 24


def test_v2_occupancy_collision_falls_back(setup):
    import numpy as np
    from magic_hour_subtitles.models import FrameAnalysis
    occupied = np.ones((10,10),dtype=float)
    frame = FrameAnalysis(.5,0,10,10,occupied,occupied,occupied,occupied)
    treatment = Treatment.parse(proposal(),setup[3],VideoDirection.parse(DIRECTION),set())
    output, _, report = apply_treatments(setup[3],{0:treatment},setup[4],setup[5],setup[2],setup[6],setup[7],analyses=[frame])
    assert output == setup[4] and not report["applied"]


def test_v2_cut_trims_silent_hold_and_preserves_speech_position(setup):
    import numpy as np
    from magic_hour_subtitles.models import FrameAnalysis
    empty = np.zeros((10,10),dtype=float)
    frames = [FrameAnalysis(t,0,10,10,empty,empty,empty,scene_cut=True) for t in [.6,1.5]]
    treatment = Treatment.parse(proposal(),setup[3],VideoDirection.parse(DIRECTION),set())
    output, _, report = apply_treatments(setup[3],{0:treatment},setup[4],setup[5],setup[2],setup[6],setup[7],analyses=frames)
    assert report["applied"] == [0], report
    creative = [s for s in output if s.visual_style]
    assert creative[-1].end == 1.5
    positions = {}
    for state in creative:
        for word in state.rendered_words:
            positions.setdefault(word.raw_start,set()).add((word.x,word.y))
    assert all(len(p)==1 for p in positions.values())


def test_v2_two_line_replay_is_deterministic(setup):
    class Lines(OfflineProvider):
        def request(self,stage,instruction,payload,images=()):
            if stage == "captions":
                return {"treatments":[dict(two_lines(),caption_id=i) for i in payload["target_ids"]]}
            return super().request(stage,instruction,payload,images)
    with patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider",return_value=Lines()):
        original, places, report = run_contextual_planning(*setup)
    assert report["validation"]["applied"] == [0,1]
    path = setup[0].output_video.parent/"out.creative"/"plan.json"
    saved = json.loads(path.read_text())
    assert saved["version"] == "creative-plan-2" and len(saved["treatments"][0]["lines"]) == 2
    replay, replay_places, _ = run_contextual_planning(replace(setup[0],creative_plan=path),*setup[1:])
    assert replay == original and places == replay_places
    saved["treatments"][0]["lines"][0]["word_end"] = 99
    path.write_text(json.dumps(saved))
    output, _, report = run_contextual_planning(replace(setup[0],creative_plan=path),*setup[1:])
    assert report["validation"]["applied"] == [1]


def test_v2_missing_glyph_retains_baseline(setup):
    raw = proposal()
    plans = list(setup[3])
    words = [replace(w,text="\U0010ffff") if i==0 else w for i,w in enumerate(plans[0].caption.words)]
    plans[0] = replace(plans[0],caption=Caption(words))
    placements = [replace(setup[5][0],caption_plan=plans[0]),setup[5][1]]
    treatment = Treatment.parse(raw,plans,VideoDirection.parse(DIRECTION),set())
    output, _, report = apply_treatments(plans,{0:treatment},setup[4],placements,setup[2],setup[6],setup[7])
    assert not report["applied"] and output == setup[4]


def test_enabled_vision_reaches_frame_sampler(setup):
    config = replace(setup[0], ai_vision=True)
    with patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider", return_value=OfflineProvider()), \
         patch("magic_hour_subtitles.creative_planning.runtime.sample_frames", return_value=[]) as sample:
        _, _, report = run_contextual_planning(config, *setup[1:])
    sample.assert_called_once()
    assert report["status"] == "applied"


def test_local_treatment_constrains_emphasis_and_line_boundaries(tmp_path):
    row = proposal(0)
    row["emphasis"] = [1, 2, 3, 4]  # more than 3
    row["lines"] = [
        dict(row["lines"][0], word_start=0, word_end=1),
        dict(row["lines"][0], word_start=3, word_end=5),  # gap and exceeds word_count
    ]
    raw = {"treatments": [row]}
    payload = {
        "direction": DIRECTION,
        "allowed_anchors": ["center"],
        "captions": [{"caption_id": 0, "words": ["word0", "word1", "word2", "word3"]}],
    }
    provider = LocalJsonProvider(tmp_path, model="fixture-local")
    with patch.object(provider, "_generate_text", return_value=json.dumps(raw)):
        result = provider.request("captions", "JSON", payload)
    treatment = result["treatments"][0]
    assert treatment["emphasis"] == [1, 2, 3]
    lines = treatment["lines"]
    assert len(lines) == 2
    assert lines[0]["word_start"] == 0
    assert lines[0]["word_end"] == 1
    assert lines[1]["word_start"] == 1
    assert lines[1]["word_end"] == 4


def test_vision_chunking_handles_large_batches(tmp_path):
    import io
    provider = LocalJsonProvider(tmp_path, model="ollama:llama3.2", vision_model="ollama:moondream")
    images = [f"data:image/jpeg;base64,{i}" for i in range(4)]
    payload_obs = [{"frame_id": i, "timestamp": float(i)} for i in range(4)]

    call_counts = []
    def fake_urlopen(req, timeout=None):
        req_data = json.loads(req.data.decode("utf-8"))
        imgs = req_data["messages"][0]["images"]
        call_counts.append(len(imgs))
        obs = [{"frame_id": i, "description": "speaker"} for i in range(len(imgs))]
        resp = {"message": {"content": json.dumps({"observations": obs})}}
        bio = io.BytesIO(json.dumps(resp).encode("utf-8"))
        return bio

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        raw = provider._generate_vision_ollama("sample instruction", payload_obs, images)
    parsed = json.loads(raw)
    assert len(call_counts) == 2
    assert call_counts == [2, 2]
    assert len(parsed["observations"]) == 4


def test_provider_vision_failure_falls_back_safely(setup):
    class FailingVisionProvider(OfflineProvider):
        def request(self, stage, instruction, payload, images=()):
            if stage == "vision":
                raise PlanningUnavailable("HTTP Error 400: Context limit exceeded")
            return super().request(stage, instruction, payload, images)

    provider = FailingVisionProvider()
    samples = [dict(frame_id=i, timestamp=float(i), image=f"data:image/jpeg;base64,{i}") for i in range(4)]
    result, report = plan_creative(provider, setup[3], setup[2], samples=samples, allowed_anchors=["center"])
    assert report["vision_fallback"]
    assert "HTTP Error 400" in report["vision_fallback"][0]
    # Captions still successfully planned despite vision failure
    assert len(result) == len(setup[3])


def test_smaller_treatment_generation_requests_preserve_caption_ordering(setup):
    # 9 captions should be batched into [0..3], [4..7], [8] with BATCH_SIZE = 4
    many_plans = analyze_captions([
        Caption([Word(f"w{i}", float(i), float(i + 1))]) for i in range(9)
    ])
    target_batches = []
    class BatchTracker(OfflineProvider):
        def request(self, stage, instruction, payload, images=(), **kwargs):
            if stage == "captions":
                target_batches.append(list(payload["target_ids"]))
                rows = []
                for i in payload["target_ids"]:
                    row = proposal(i)
                    row["emphasis"] = []
                    row["lines"] = [dict(row["lines"][0], word_start=0, word_end=1)]
                    rows.append(row)
                return {"treatments": rows}
            return super().request(stage, instruction, payload, images)

    tracker = BatchTracker()
    result, report = plan_creative(tracker, many_plans, setup[2], allowed_anchors=["center"])
    assert target_batches == [[0, 1, 2, 3], [4, 5, 6, 7], [8]]
    assert list(result.keys()) == list(range(9))


def test_treatment_generation_token_limit_passed(setup):
    many_plans = analyze_captions([
        Caption([Word(f"w{i}", float(i), float(i + 1))]) for i in range(9)
    ])
    captured_max_tokens = []
    class TokenTracker(OfflineProvider):
        def request(self, stage, instruction, payload, images=(), max_tokens=None, **kwargs):
            if stage == "captions":
                captured_max_tokens.append(max_tokens)
                rows = []
                for i in payload["target_ids"]:
                    row = proposal(i)
                    row["emphasis"] = []
                    row["lines"] = [dict(row["lines"][0], word_start=0, word_end=1)]
                    rows.append(row)
                return {"treatments": rows}
            return super().request(stage, instruction, payload, images)

    tracker = TokenTracker()
    result, _ = plan_creative(tracker, many_plans, setup[2], allowed_anchors=["center"])
    assert len(result) == 9
    # Batches of size 4: min(2048, max(512, 4*320 + 128)) = 1408
    assert captured_max_tokens[0] == 1408
    assert captured_max_tokens[1] == 1408
    # Batch of size 1: min(2048, max(512, 1*320 + 128)) = 512
    assert captured_max_tokens[2] == 512


def test_partial_batch_fallback_and_timeout_isolation(setup):
    # 10 captions: batches [0..3], [4..7], [8..9]
    # Batch 1 (4..7) times out or raises PlanningUnavailable;
    # Batches 0 and 2 succeed. Only batch 1 should fall back.
    many_plans = analyze_captions([
        Caption([Word(f"w{i}", float(i), float(i + 1))]) for i in range(10)
    ])
    class FaultyBatchProvider(OfflineProvider):
        def request(self, stage, instruction, payload, images=(), **kwargs):
            if stage == "captions":
                target_ids = payload["target_ids"]
                if 4 in target_ids:
                    raise PlanningUnavailable("Ollama text generation timed out")
                rows = []
                for i in target_ids:
                    row = proposal(i)
                    row["emphasis"] = []
                    row["lines"] = [dict(row["lines"][0], word_start=0, word_end=1)]
                    rows.append(row)
                return {"treatments": rows}
            return super().request(stage, instruction, payload, images)

    result, report = plan_creative(FaultyBatchProvider(), many_plans, setup[2], allowed_anchors=["center"])
    # Batch 0 (0,1,2,3) and Batch 2 (8,9) succeeded -> 6 captions
    assert set(result.keys()) == {0, 1, 2, 3, 8, 9}
    assert report["planned_count"] == 6
    assert report["fallback_count"] == 4
    assert any(r.get("stage") == "batch" and r.get("start") == 4 for r in report["rejected"])



def test_production_pipeline_works_when_ollama_unavailable(setup):
    from magic_hour_subtitles.pipeline import run_pipeline
    config, _, video, plans, states, placements, _, _ = setup
    words_list = [w for p in plans for w in p.caption.words]
    with patch("magic_hour_subtitles.pipeline.transcribe", return_value=words_list), \
         patch("magic_hour_subtitles.pipeline.align_words", side_effect=lambda _, w, **kw: w), \
         patch("magic_hour_subtitles.creative_planning.runtime.LocalJsonProvider") as mock_prov:
        mock_prov.return_value.vision_model = "moondream"
        mock_prov.return_value.events = []
        mock_prov.return_value.request.side_effect = PlanningUnavailable("Connection refused: Ollama down")
        # Ensure run_contextual_planning falls back safely
        fallback_states, fallback_placements, report = run_contextual_planning(config, setup[1], video, plans, states, placements, setup[6], setup[7])
        assert report["status"] == "fallback"
        assert fallback_states is states


