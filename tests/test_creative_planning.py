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
    return dict(caption_id=index, emphasis=[2], body_font="manrope_extra_bold", accent_font="italianno_regular",
                body_color="#FFFFFF", accent_color="#EADC52", scale=1.2, composition="inline", anchor="center",
                uppercase=False, animation="subtle", reason="Emphasize the conclusion", evidence=[], **changes)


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
    config = PipelineConfig(source, tmp_path / "out.mp4", style, layout, ai_creative=True)
    return config, source, video, plans, states, placements, style, layout


@pytest.mark.parametrize("field,value", [
    ("caption_id", -1), ("caption_id", True), ("emphasis", [1, 0]), ("emphasis", [9]),
    ("body_font", "invented"), ("accent_color", "red"), ("accent_color", "#000000"),
    ("scale", float("nan")), ("scale", 99), ("anchor", "upper"), ("uppercase", "yes"),
    ("animation", "execute"), ("evidence", [99]),
])
def test_reject_invalid_model_fields(setup, field, value):
    raw = proposal()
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
    assert output == states and not report["applied"]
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
    row.update(body_color="", accent_color="", composition="hero_second_line", anchor="0", evidence=["2"])
    raw = {"treatments": [row]}
    payload = {"direction": DIRECTION, "allowed_anchors": ["center"], "observations": [{"frame_id": 2}]}
    provider = LocalJsonProvider(tmp_path, model="fixture-local")
    with patch.object(provider, "_generate_text", return_value=json.dumps(raw)):
        result = provider.request("captions", "JSON", payload)
    row = result["treatments"][0]
    assert row["body_color"] == "#FFFFFF" and row["accent_color"] == "#EADC52"
    assert row["composition"] == "hero-second-line" and row["anchor"] == "center"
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
    second["accent_font"] = "manrope_extra_bold"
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
    provider = LocalJsonProvider(tmp_path)
    with patch.object(provider, "_generate_vision", return_value="The speaker is holding a gaming laptop."):
        res = provider.request("vision", "instruction", [{"frame_id": 0, "timestamp": 1.2}], ["b64"])
    assert res["observations"][0]["frame_id"] == 0
    assert "gaming laptop" in res["observations"][0]["description"]

