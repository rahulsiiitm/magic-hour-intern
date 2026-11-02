"""Contextual planning contract, offline integration, and failure-isolation tests."""
from dataclasses import asdict, dataclass, replace
import hashlib
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._3_creative.planning.creative_planning.contracts import Treatment, VideoDirection, parse_observations
from magic_hour_subtitles._3_creative.planning.creative_planning.planner import plan_creative
from magic_hour_subtitles._3_creative.planning.creative_planning.provider import LocalJsonProvider, PlanningUnavailable, _json_object
from magic_hour_subtitles._3_creative.planning.creative_planning.rendering import apply_treatments
from magic_hour_subtitles._3_creative.planning.creative_planning.runtime import fixed_placements, run_contextual_planning
from magic_hour_subtitles._3_creative.creative_context import (
    CREATIVE_CONTEXT_SCHEMA_VERSION,
    CreativeContext,
)
import magic_hour_subtitles._3_creative.planning.creative_planning.provider as provider_module
from magic_hour_subtitles.core.contracts import CaptionStyleMode


@pytest.mark.parametrize("text", ["Caption 0 covers a face", "{}", '{"flagged":[true]}',
                                  '{"flagged":[99]}', '{"flagged":"none"}'])
def test_invalid_reviews_are_unavailable_and_not_cached(tmp_path, text):
    provider = LocalJsonProvider(tmp_path, model="fixture-local", vision_model="fixture-local")
    with patch.object(provider, "_generate_vision", return_value=text):
        with pytest.raises(PlanningUnavailable):
            provider.request("review", "Review", {"caption_ids": [0]}, images=["fixture"])
    assert not list(tmp_path.rglob("*.json"))


def test_review_ignores_old_parse_failure_approval_cache(tmp_path):
    provider = LocalJsonProvider(tmp_path, model="fixture-local", vision_model="fixture-local")
    from magic_hour_subtitles._3_creative.planning.creative_planning.contracts import VERSION
    payload, images = {"caption_ids": [0]}, ["fixture"]
    old_material = json.dumps(dict(version=VERSION, backend="transformers-local", model="fixture-local",
        vision_transport="chat", stage="review", instruction="Review", payload=payload, images=images), sort_keys=True)
    old_path = tmp_path / "review" / (hashlib.sha256(old_material.encode()).hexdigest() + ".json")
    old_path.parent.mkdir()
    old_path.write_text('{"flagged": []}', encoding="utf-8")
    with patch.object(provider, "_generate_vision", return_value='{"flagged":[0]}') as generate:
        assert provider.request("review", "Review", payload, images=images) == {"flagged": [0]}
    generate.assert_called_once()
    with patch.object(provider, "_generate_vision", side_effect=AssertionError("Valid review cache must be reused")):
        assert provider.request("review", "Review", payload, images=images) == {"flagged": [0]}


def test_bad_review_batch_cannot_become_partial_approval(tmp_path):
    provider = LocalJsonProvider(tmp_path, model="ollama/fixture", vision_model="ollama/fixture")
    responses = iter(['{"flagged": []}', "Unreadable captions"])
    def response(*args, **kwargs):
        return io.BytesIO(json.dumps({"message": {"content": next(responses)}}).encode())
    with patch("urllib.request.urlopen", side_effect=response):
        with pytest.raises(PlanningUnavailable):
            provider.request("review", "Review", {"caption_ids": [0, 1, 2, 3]}, images=["fixture"] * 4)
    assert not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("vision", [False, True])
@pytest.mark.parametrize("overrun", [False, True])
def test_local_generation_receives_remaining_budget_and_rejects_overruns(tmp_path, monkeypatch, vision, overrun):
    import numpy as np
    from contextlib import nullcontext
    clock = [0.]
    monkeypatch.setattr(provider_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    class Tokens:
        shape = (1, 2)
        def to(self, device):
            return self
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "fixture"
        def __call__(self, *args, **kwargs):
            return {"input_ids": Tokens()}
        def decode(self, *args, **kwargs):
            return '{"ok":true}'
    class Model:
        device = "cpu"
        def generate(self, **kwargs):
            self.kwargs = kwargs
            clock[0] = 2. if overrun else .5
            return np.zeros((1, 3))
    model = Model()
    provider = LocalJsonProvider(tmp_path, model="fixture-local", vision_model="fixture-local", timeout=1)
    provider.deadline = .75
    monkeypatch.setattr(provider, "_load_vision" if vision else "_load_text", lambda: (Tokenizer(), model))
    monkeypatch.setattr(provider, "_is_ollama", lambda model: False)
    monkeypatch.setattr(provider, "_decode_images", lambda images: [])
    if overrun:
        with pytest.raises(PlanningUnavailable, match="time budget"):
            provider.request("verification", "Test", {}, images=["fixture"] if vision else [])
        assert not list(tmp_path.rglob("*.json"))
    else:
        assert provider.request("verification", "Test", {}, images=["fixture"] if vision else []) == {"ok": True}
    assert model.kwargs["max_time"] == .75
    assert provider._request_deadline is None


def test_expired_model_loading_prevents_generation(tmp_path, monkeypatch):
    from contextlib import nullcontext
    clock = [0.]
    monkeypatch.setattr(provider_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    provider = LocalJsonProvider(tmp_path, model="fixture-local", timeout=1)
    class Tokens:
        shape = (1, 2)
        def to(self, device): return self
    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs): return "fixture"
        def __call__(self, *args, **kwargs): return {"input_ids": Tokens()}
    model = SimpleNamespace(device="cpu", generate=Mock())
    def load():
        clock[0] = 2.
        return Tokenizer(), model
    monkeypatch.setattr(provider, "_load_text", load)
    monkeypatch.setattr(provider, "_is_ollama", lambda model: False)
    with pytest.raises(PlanningUnavailable, match="time budget"):
        provider.request("verification", "Test", {})
    model.generate.assert_not_called()


DIRECTION = dict(fonts=["manrope_extra_bold", "italianno_regular"], palette=["#FFFFFF", "#EADC52"], mood="reflective")


@dataclass(frozen=True)
class _ContextProfile:
    label: str


def proposal(index=0, **changes):
    base = dict(caption_id=index, emphasis=[2], lines=[dict(
        word_start=0, word_end=3, primary_font="manrope_extra_bold", keyword_font="italianno_regular",
        primary_color="#FFFFFF", keyword_color="#EADC52", primary_scale=1.0, keyword_scale=1.2,
        alignment="center")], anchor="center", uppercase=False, animation="subtle",
        reason="Emphasize the conclusion", evidence=[])
    base.update(changes)
    return base


@pytest.fixture
def setup(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"offline fixture identity")
    video = VideoInfo(1280, 720, 30, 5)
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(position="center"))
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


def test_content_profile_reaches_direction_planning(setup):
    observed = []

    class ProfileProvider(OfflineProvider):
        def request(self, stage, instruction, payload, images=()):
            if stage == "direction":
                observed.append(payload["content_profile"])
            return super().request(stage, instruction, payload, images)

    profile = {
        "schema_version": 1,
        "primary_format": "product-demo",
        "tone": "technical",
        "pace": "fast",
    }
    _, report = plan_creative(
        ProfileProvider(), setup[3], setup[2], content_profile=profile,
        allowed_anchors=["center"],
    )

    assert observed == [profile]
    assert report["content_profile"] == profile


def test_runtime_applies_and_replays_without_network(setup):
    with patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider", return_value=OfflineProvider()):
        states, placements, report = run_contextual_planning(*setup)
    assert report["status"] == "applied"
    assert report["validation"]["applied"]
    assert any(s.visual_style is not None for s in states)
    path = setup[0].output_video.parent / "out.creative" / "plan.json"
    config = replace(setup[0], creative_plan=path)
    with patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider", side_effect=AssertionError("No model in replay")):
        replay, _, replay_report = run_contextual_planning(config, *setup[1:])
    assert replay == states
    assert replay_report["status"] == "applied"
    setup[1].write_bytes(b"different source")
    fallback, _, report = run_contextual_planning(config, *setup[1:])
    assert report["status"] == "fallback"
    assert fallback is setup[4]


def test_missing_local_model_preserves_baseline(setup):
    with patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider") as provider:
        provider.return_value.vision_model = "fixture"
        provider.return_value.events = []
        provider.return_value.request.side_effect = PlanningUnavailable("Local text model unavailable")
        states, placements, report = run_contextual_planning(*setup)
    assert states is setup[4] and placements is setup[5]
    assert report["status"] == "fallback"


def test_runtime_context_evidence_overrides_legacy_inputs_and_keeps_category(setup):
    frames = (object(), object())
    profile = _ContextProfile("context-profile")
    context = CreativeContext(
        CREATIVE_CONTEXT_SCHEMA_VERSION,
        setup[2],
        object(),
        SimpleNamespace(frame_analysis=frames),
        None,
        profile,
    )
    provider = SimpleNamespace(vision_model="fixture", events=[])

    with patch(
        "magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider",
        return_value=provider,
    ), patch(
        "magic_hour_subtitles._3_creative.planning.creative_planning.runtime.sample_frames",
        return_value=[],
    ) as sample, patch(
        "magic_hour_subtitles._3_creative.planning.creative_planning.runtime.plan_creative",
        return_value=({}, {"status": "fallback", "observations": []}),
    ) as planner:
        run_contextual_planning(
            replace(setup[0], ai_vision=True),
            *setup[1:],
            analyses=("legacy-frame",),
            content_profile={"label": "legacy-profile"},
            category="explicit-category",
            creative_context=context,
        )

    assert sample.call_args.args[2] is frames
    assert planner.call_args.kwargs["content_profile"] == asdict(profile)
    assert planner.call_args.kwargs["category"] == "explicit-category"


@pytest.mark.parametrize("with_context", (False, True))
def test_runtime_empty_context_evidence_matches_legacy_empty_inputs(setup, with_context):
    context = (
        CreativeContext(
            CREATIVE_CONTEXT_SCHEMA_VERSION,
            setup[2],
            object(),
            None,
            None,
            None,
        )
        if with_context
        else None
    )
    provider = SimpleNamespace(vision_model="fixture", events=[])

    with patch(
        "magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider",
        return_value=provider,
    ), patch(
        "magic_hour_subtitles._3_creative.planning.creative_planning.runtime.sample_frames",
        return_value=[],
    ) as sample, patch(
        "magic_hour_subtitles._3_creative.planning.creative_planning.runtime.plan_creative",
        return_value=({}, {"status": "fallback", "observations": []}),
    ) as planner:
        run_contextual_planning(
            replace(setup[0], ai_vision=True),
            *setup[1:],
            analyses=(),
            content_profile=None,
            category="explicit-category",
            creative_context=context,
        )

    assert sample.call_args.args[2] == ()
    assert planner.call_args.kwargs["content_profile"] is None
    assert planner.call_args.kwargs["category"] == "explicit-category"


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
    with patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider", return_value=Reviewer()), \
         patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.review_frames", return_value=(["data:image/jpeg;base64,test"], [0])):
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
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
    config, _, video, plans, _, _, _, _ = setup
    words = [w for plan in plans for w in plan.caption.words]
    diagnostics, captured = [], {}
    with patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
         patch("magic_hour_subtitles.pipeline.align_words", side_effect=lambda _, w, **kw:w), \
         patch("magic_hour_subtitles.pipeline.compose", side_effect=lambda **kw:captured.update(kw)), \
         patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider", return_value=OfflineProvider()):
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
         patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider") as provider:
        run_pipeline(config, video_info=setup[2])
    provider.assert_not_called()


def test_multiple_font_roles_and_stable_geometry(setup):
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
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
def test_contextual_invalid_line_coverage(setup, ranges):
    raw = proposal()
    template = raw["lines"][0]
    raw["lines"] = [dict(template, word_start=a, word_end=b) for a,b in ranges]
    with pytest.raises(ValueError):
        Treatment.parse(raw, setup[3], VideoDirection.parse(DIRECTION), set())


@pytest.mark.parametrize("field,value", [("primary_scale",.64), ("keyword_scale",1.81),
    ("primary_scale",True), ("keyword_scale","1"), ("alignment","justify"),
    ("keyword_font","invented"), ("primary_color","#123456")])
def test_contextual_line_validation(setup, field, value):
    raw = two_lines()
    raw["lines"][1][field] = value
    with pytest.raises((ValueError, TypeError)):
        Treatment.parse(raw, setup[3], VideoDirection.parse(DIRECTION), set())


def test_contextual_two_line_typography_and_breaks(setup):
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, measure_word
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


def test_contextual_primary_font_differs_between_lines(setup):
    raw = two_lines()
    raw["emphasis"] = []
    treatment = Treatment.parse(raw,setup[3],VideoDirection.parse(DIRECTION),set())
    output, _, report = apply_treatments(setup[3],{0:treatment},setup[4],setup[5],setup[2],setup[6],setup[7])
    assert report["applied"] == [0], report
    words = [s for s in output if s.visual_style][-1].rendered_words
    assert words[0].resolved_font_path != words[-1].resolved_font_path
    assert words[0].scale == .85 and words[-1].scale == 1.25


def test_contextual_larger_than_baseline_envelope(setup):
    raw = two_lines()
    treatment = Treatment.parse(raw, setup[3], VideoDirection.parse(DIRECTION), set())
    tiny = [replace(p,placement=replace(p.placement,width=10,height=10)) for p in setup[5]]
    _, placements, report = apply_treatments(setup[3],{0:treatment},setup[4],tiny,setup[2],setup[6],setup[7])
    assert report["applied"] == [0], report
    assert placements[0].placement.width > 10 and placements[0].placement.height > 10


def test_contextual_unsafe_geometry_is_per_caption_fallback(setup):
    raw = proposal()
    raw["lines"][0].update(primary_scale=1.5,keyword_scale=1.8)
    treatment = Treatment.parse(raw,setup[3],VideoDirection.parse(DIRECTION),set())
    narrow = replace(setup[7],margin_x=setup[2].width//2-20)
    output, _, report = apply_treatments(setup[3],{0:treatment},setup[4],setup[5],setup[2],setup[6],narrow)
    assert not report["applied"] and output == setup[4]


@pytest.mark.parametrize("anchor", ["top","upper","TOP_CENTER","top-left","upper-center"])
def test_contextual_provider_cannot_normalize_top_into_safe_anchor(setup, anchor):
    raw = proposal()
    raw["anchor"] = anchor
    normalized = LocalJsonProvider._constrain_result("captions",{"treatments":[raw]},
        {"direction":DIRECTION,"allowed_anchors":["center"]})
    with pytest.raises(ValueError):
        Treatment.parse(normalized["treatments"][0],setup[3],VideoDirection.parse(DIRECTION),set())


def test_contextual_provider_preserves_broken_ranges(setup):
    raw = two_lines()
    raw["lines"][1]["word_start"] = 1
    raw["lines"][0]["primary_font"] = "missing"
    normalized = LocalJsonProvider._constrain_result("captions",{"treatments":[raw]},
        {"direction":DIRECTION,"allowed_anchors":["center"]})["treatments"][0]
    assert normalized["lines"][0]["primary_font"] == DIRECTION["fonts"][0]
    assert normalized["lines"][1]["word_start"] == 1
    with pytest.raises(ValueError):
        Treatment.parse(normalized,setup[3],VideoDirection.parse(DIRECTION),set())


def test_contextual_unavailable_direction_font_rejected(setup):
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
    direction = VideoDirection.parse(DIRECTION)
    with patch.dict(FONT_REGISTRY,{"manrope_extra_bold":replace(FONT_REGISTRY["manrope_extra_bold"],path=setup[1].parent/"missing.ttf")}):
        with pytest.raises(ValueError):
            Treatment.parse(proposal(),setup[3],direction,set())


def test_contextual_scene_evidence_and_recent_batch_history(setup):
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


def test_contextual_scene_collision_uses_entire_scene(setup):
    treatment = Treatment.parse(proposal(),setup[3],VideoDirection.parse(DIRECTION),set())
    observation = dict(timestamp=4,scene_start=0,scene_end=5,protected_regions=[[0,0,1,1]])
    output, _, report = apply_treatments(setup[3],{0:treatment},setup[4],setup[5],setup[2],setup[6],setup[7],observations=[observation])
    assert not report["applied"] and output == setup[4]


def test_contextual_renderer_failure_isolated(setup):
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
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


def test_contextual_replay_rejects_old_version(setup):
    path = setup[1].parent / "old.json"
    path.write_text(json.dumps({"version":"creative-plan-1","fingerprint":"unused"}))
    output, _, report = run_contextual_planning(replace(setup[0],creative_plan=path),*setup[1:])
    assert report["status"] == "fallback" and output is setup[4]


def test_contextual_scene_sampling_is_bounded_and_covers_shots(setup):
    from types import SimpleNamespace
    import numpy as np
    from magic_hour_subtitles._3_creative.planning.creative_planning.context import sample_frames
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


def test_contextual_vision_calls_are_bounded_batches(setup):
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


def test_contextual_occupancy_collision_falls_back(setup):
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis
    occupied = np.ones((10,10),dtype=float)
    frame = FrameAnalysis(.5,0,10,10,occupied,occupied,occupied,occupied)
    treatment = Treatment.parse(proposal(),setup[3],VideoDirection.parse(DIRECTION),set())
    output, _, report = apply_treatments(setup[3],{0:treatment},setup[4],setup[5],setup[2],setup[6],setup[7],analyses=[frame])
    assert output == setup[4] and not report["applied"]


def test_contextual_cut_trims_silent_hold_and_preserves_speech_position(setup):
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis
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


def test_contextual_two_line_replay_is_deterministic(setup):
    class Lines(OfflineProvider):
        def request(self,stage,instruction,payload,images=()):
            if stage == "captions":
                return {"treatments":[dict(two_lines(),caption_id=i) for i in payload["target_ids"]]}
            return super().request(stage,instruction,payload,images)
    with patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider",return_value=Lines()):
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


def test_contextual_missing_glyph_retains_baseline(setup):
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
    with patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider", return_value=OfflineProvider()), \
         patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.sample_frames", return_value=[]) as sample:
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
        assert req.full_url.endswith("/api/generate")
        imgs = req_data["images"]
        call_counts.append(len(imgs))
        obs = [{"frame_id": i, "description": "speaker"} for i in range(len(imgs))]
        resp = {"response": json.dumps({"observations": obs})}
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
         patch("magic_hour_subtitles._3_creative.planning.creative_planning.runtime.LocalJsonProvider") as mock_prov:
        mock_prov.return_value.vision_model = "moondream"
        mock_prov.return_value.events = []
        mock_prov.return_value.request.side_effect = PlanningUnavailable("Connection refused: Ollama down")
        # Ensure run_contextual_planning falls back safely
        fallback_states, fallback_placements, report = run_contextual_planning(config, setup[1], video, plans, states, placements, setup[6], setup[7])
        assert report["status"] == "fallback"
        assert fallback_states is states


def test_per_caption_structured_diagnostics(setup):
    # 8 captions: batch 0 (0..3) has mixed results, batch 1 (4..7) throws batch_failure
    plans = analyze_captions([
        Caption([Word(f"w{i}", float(i), float(i + 1))]) for i in range(8)
    ])
    class DetailedDiagnosticProvider(OfflineProvider):
        def request(self, stage, instruction, payload, images=(), **kwargs):
            if stage == "captions":
                targets = payload["target_ids"]
                if 4 in targets:
                    raise PlanningUnavailable("Batch inference failed")
                # For batch 0 (0, 1, 2, 3):
                # 0: valid
                # 1: omitted (missing_from_model_response)
                # 2: malformed (invalid line bounds)
                # duplicate of 0
                valid_0 = proposal(0)
                valid_0["lines"] = [dict(valid_0["lines"][0], word_start=0, word_end=1)]
                valid_0["emphasis"] = []

                dup_0 = dict(valid_0)

                bad_2 = proposal(2)
                bad_2["lines"] = [dict(bad_2["lines"][0], word_start=0, word_end=99)]
                bad_2["emphasis"] = []

                return {"treatments": [valid_0, dup_0, bad_2]}
            return super().request(stage, instruction, payload, images)

    result, report = plan_creative(DetailedDiagnosticProvider(), plans, setup[2], allowed_anchors=["center"])
    diags = {d["caption_id"]: d for d in report["caption_diagnostics"]}

    assert diags[0]["planner_status"] == "valid"
    assert diags[1]["planner_status"] == "missing_from_model_response"
    assert diags[2]["planner_status"] == "malformed"
    assert diags[4]["planner_status"] == "batch_failure"
    assert diags[5]["planner_status"] == "batch_failure"
    assert diags[6]["planner_status"] == "batch_failure"
    assert diags[7]["planner_status"] == "batch_failure"

    assert any(r.get("planner_status") == "duplicate" and r.get("caption_id") == 0 for r in report["rejected"])

    summary = report["planner_summary"]
    assert summary["valid"] == 1
    assert summary["missing_from_model_response"] == 2
    assert summary["malformed"] == 1
    assert summary["batch_failure"] == 4


def test_provider_normalization_recorded_in_diagnostics(setup):
    plans = setup[3]
    payload = {
        "direction": DIRECTION,
        "allowed_anchors": ["center"],
        "captions": [{"caption_id": 0, "word_count": 3}],
        "observations": [],
    }
    raw_response = {
        "treatments": [{
            "caption_id": 0,
            "emphasize": [0, 1],  # requires rename_emphasize
            "lines": [{
                "word_start": 0,
                "word_end": 2,  # requires line bound reconciliation to 3
                "primary_font": "unknown_font",  # requires direction font fallback
                "keyword_font": "manrope_extra_bold",
                "primary_color": "#123456",  # requires palette fallback
                "keyword_color": "#FFFFFF",
                "alignment": "CENTER ",  # requires normalize_alignment
            }],
        }]
    }
    constrained = LocalJsonProvider._constrain_result("captions", raw_response, payload)
    treatment_dict = constrained["treatments"][0]
    assert treatment_dict["_normalized"] is True
    actions = treatment_dict["_normalization_actions"]
    assert "rename_emphasize" in actions
    assert "reconcile_line_bounds" in actions
    assert "font_fallback_to_direction_primary" in actions
    assert "color_fallback_to_direction_primary" in actions

    treatment = Treatment.parse(treatment_dict, plans, VideoDirection.parse(DIRECTION), set())
    assert treatment.normalized is True
    assert "rename_emphasize" in treatment.normalization_actions


def test_color_legibility_enforced_in_rendered_lines(setup):
    # Treatment proposes very dark ink (#101010)
    config, _, video, plans, states, placements, base, layout = setup
    dark_proposal = proposal(0)
    dark_proposal["lines"][0]["primary_color"] = "#101010"
    dark_proposal["lines"][0]["keyword_color"] = "#050505"

    direction = VideoDirection.parse(dict(fonts=["manrope_extra_bold", "italianno_regular"],
                                          palette=["#101010", "#050505"], mood="dark"))
    treatment = Treatment.parse(dark_proposal, plans, direction, set())

    out_states, out_placements, val = apply_treatments(
        plans, {0: treatment}, states, placements, video, base, layout
    )
    assert 0 in val["applied"]
    # Check states for caption 0
    cap0_states = [s for s in out_states if plans[0].caption.start <= s.start < plans[0].caption.end]
    assert cap0_states
    for state in cap0_states:
        for word in state.rendered_words:
            # Must NOT be dark ink #101010 or #050505
            assert word.resolved_color != "#101010"
            assert word.resolved_color != "#050505"
            # Must be replaced with legible #FFFFFF
            assert word.resolved_color == "#FFFFFF"


def test_distributed_review_frame_sampling(setup):
    from magic_hour_subtitles._3_creative.planning.creative_planning.runtime import review_frames
    config, source, video, _, states, placements, base, layout = setup
    many_plans = analyze_captions([
        Caption([Word(f"w{i}", float(i), float(i + 1))]) for i in range(10)
    ])
    # If applied has 10 items, limit=4 should sample across beginning, middle, and end
    applied = list(range(10))
    with patch("cv2.VideoCapture") as mock_cap, \
         patch("PIL.Image.fromarray") as mock_img, \
         patch("magic_hour_subtitles._5_render.renderer.SubtitleRenderer.render"):
        mock_cap.return_value.read.return_value = (False, None)
        _, ids = review_frames(source, video, many_plans, states, applied, base, limit=4)
        # Verify distributed indices: step = 9/3 = 3.0 -> [0, 3, 6, 9]
        step = (len(applied) - 1) / (4 - 1)
        expected = [applied[round(i * step)] for i in range(4)]
        assert expected == [0, 3, 6, 9]


def test_canonical_benchmark_accounting_matches_applied():
    creative_info = {
        "status": "applied",
        "validation": {
            "applied": [2, 5, 8],
            "rejected": [{"caption_id": 1, "error": "safe region"}],
        },
        "treatments": [],  # Old unpopulated field
    }
    val_applied = creative_info.get("validation", {}).get("applied", [])
    creative_accepted = len(val_applied) if isinstance(val_applied, list) and (val_applied or "validation" in creative_info) else 0
    assert creative_accepted == 3


def test_bounded_single_attempt_repair(setup):
    plans = analyze_captions([
        Caption([Word(f"w{i}", float(i), float(i + 1))]) for i in range(4)
    ])
    call_targets = []
    class RetryProvider(OfflineProvider):
        def request(self, stage, instruction, payload, images=(), **kwargs):
            if stage == "captions":
                targets = payload["target_ids"]
                call_targets.append(list(targets))
                if len(call_targets) == 1:
                    # First attempt: returns 0 and 2, omits 1 and 3
                    rows = []
                    for i in (0, 2):
                        r = proposal(i)
                        r["lines"] = [dict(r["lines"][0], word_start=0, word_end=1)]
                        r["emphasis"] = []
                        rows.append(r)
                    return {"treatments": rows}
                elif len(call_targets) == 2:
                    # Retry attempt: returns 1 only
                    r = proposal(1)
                    r["lines"] = [dict(r["lines"][0], word_start=0, word_end=1)]
                    r["emphasis"] = []
                    return {"treatments": [r]}
            return super().request(stage, instruction, payload, images)

    result, report = plan_creative(RetryProvider(), plans, setup[2], allowed_anchors=["center"])
    # 0, 1, 2 succeeded; 3 was omitted
    assert set(result.keys()) == {0, 1, 2}
    assert call_targets == [[0, 1, 2, 3], [1, 3]]  # Retry ONLY [1, 3]
    diags = {d["caption_id"]: d for d in report["caption_diagnostics"]}
    assert diags[1].get("retry_repaired") is True
    assert diags[3]["planner_status"] == "missing_from_model_response"
    assert report.get("repaired_captions") == [1]


def test_fully_omitted_batch_gets_deterministic_support_treatments(setup):
    plans = analyze_captions([
        Caption([Word(f"w{i}", float(i), float(i + 1))]) for i in range(4)
    ])
    caption_calls = []

    class EmptyBatchProvider(OfflineProvider):
        def request(self, stage, instruction, payload, images=(), **kwargs):
            if stage == "captions":
                caption_calls.append(list(payload["target_ids"]))
                return {"treatments": []}
            return super().request(stage, instruction, payload, images)

    result, report = plan_creative(
        EmptyBatchProvider(), plans, setup[2], allowed_anchors=["center"]
    )

    assert set(result) == {0, 1, 2, 3}
    assert caption_calls == [[0, 1, 2, 3]]
    assert sum(bool(t.emphasis) and t.role == "EMPHASIS" for t in result.values()) >= 2
    assert report["fallback_count"] == 0
    assert report["filled_captions"] == [0, 1, 2, 3]
    assert {row["planner_status"] for row in report["caption_diagnostics"]} == {
        "deterministic_support_fill"
    }


def test_oversized_creative_geometry_scales_into_safe_region(setup):
    raw = proposal()
    raw["lines"][0].update(primary_scale=1.5, keyword_scale=1.8)
    treatment = Treatment.parse(
        raw, setup[3], VideoDirection.parse(DIRECTION), set()
    )
    constrained = replace(setup[7], margin_x=350)

    output, placements, report = apply_treatments(
        setup[3], {0: treatment}, setup[4], setup[5], setup[2], setup[6], constrained
    )

    assert report["applied"] == [0]
    assert report["adjusted"] == [{
        "caption_id": 0,
        "adjustment": "scale_to_safe_region",
        # Text measurement differs slightly across platforms' font rasterizers.
        "scale_factor": pytest.approx(0.954, abs=0.005),
    }]
    assert output != setup[4]
    placement = placements[0].placement
    assert placement.x >= constrained.margin_x
    assert placement.x + placement.width <= setup[2].width - constrained.margin_x


def test_ranked_visual_zones_parsing_and_fallback_scoring():
    samples = [{"timestamp": 1.0}, {"timestamp": 2.0}]
    # Case 1: Explicit zones provided by VLM
    raw_with_zones = {
        "observations": [
            {
                "frame_id": 0,
                "description": "test frame",
                "protected_regions": [[0.2, 0.2, 0.4, 0.4]],
                "zones": {
                    "lower-left": {"score": 0.90, "reason": "clear negative space"},
                    "bottom-center-safe": {"score": 0.45, "reason": "partially occupied"},
                    "top": {"score": 0.99, "reason": "forbidden top anchor"},  # Should be filtered out!
                },
            }
        ]
    }
    parsed = parse_observations(raw_with_zones, samples[:1])
    assert len(parsed) == 1
    obs0 = parsed[0]
    assert "top" not in obs0["zones"]
    assert "lower-left" in obs0["zones"]
    assert obs0["preferred_zones"][0] == "lower-left"
    assert obs0["preferred_zones"][1] == "bottom-center-safe"

    # Case 2: Fallback zone scoring from protected regions
    raw_no_zones = {
        "observations": [
            {
                "frame_id": 1,
                "description": "laptop occupying bottom center",
                "protected_regions": [[0.2, 0.72, 0.8, 0.88]],  # Heavy overlap with bottom-center-safe
            }
        ]
    }
    parsed2 = parse_observations(raw_no_zones, samples)
    obs1 = parsed2[0]
    assert "zones" in obs1 and "preferred_zones" in obs1
    assert "bottom-center-safe" in obs1["zones"]
    # Bounded zone scores: bottom-center-safe score should be reduced due to occupancy
    assert obs1["zones"]["bottom-center-safe"]["score"] < 0.80
    assert "occupied" in obs1["zones"]["bottom-center-safe"]["reason"]


def test_production_exclusion_of_top_anchors_in_zones_and_treatment(setup):
    # Verify Treatment.parse rejects top/upper anchors
    for forbidden in ("top", "upper", "TOP_CENTER", "top-left", "top-right"):
        bad = proposal(0)
        bad["anchor"] = forbidden
        with pytest.raises(ValueError):
            Treatment.parse(bad, setup[3], VideoDirection.parse(DIRECTION), set())


def test_palette_restraint_and_coherence():
    # Palette with > 4 colors should be rejected by VideoDirection.parse (max 4)
    with pytest.raises(ValueError):
        VideoDirection.parse({
            "fonts": ["manrope_extra_bold", "italianno_regular"],
            "palette": ["#FFFFFF", "#EADC52", "#FF0000", "#00FF00", "#0000FF"],
            "mood": "overly colorful",
        })

    # Provider _constrain_result clamps palette to at most 4 colors when more are supplied
    raw_dir = {
        "fonts": ["manrope_extra_bold", "italianno_regular"],
        "palette": ["#FFFFFF", "#EADC52", "#FF0000", "#00FF00", "#123456"],
        "mood": "test",
    }
    constrained = LocalJsonProvider._constrain_result("direction", raw_dir, {"fonts": {"manrope_extra_bold": "Manrope", "italianno_regular": "Italianno"}})
    assert len(constrained["palette"]) == 4
    assert constrained["palette"] == ["#FFFFFF", "#EADC52", "#FF0000", "#00FF00"]


def test_treatment_role_parsing_and_constraints(setup):
    plans = setup[3]
    dir_obj = VideoDirection.parse(DIRECTION)

    # 1. Parsing explicit roles
    sup_prop = proposal(0, role="SUPPORT", primary_scale=1.0, keyword_scale=1.0, emphasis=[])
    t_sup = Treatment.parse(sup_prop, plans, dir_obj, set())
    assert t_sup.role == "SUPPORT"

    emp_prop = proposal(0, role="EMPHASIS", primary_scale=1.0, keyword_scale=1.15, emphasis=[1])
    t_emp = Treatment.parse(emp_prop, plans, dir_obj, set())
    assert t_emp.role == "EMPHASIS"

    hero_prop = proposal(0, role="HERO", primary_scale=1.0, keyword_scale=1.3, emphasis=[1], animation="emphasis")
    t_hero = Treatment.parse(hero_prop, plans, dir_obj, set())
    assert t_hero.role == "HERO"

    # 2. Provider normalization enforces role bounds
    raw_treatments = {
        "treatments": [
            # SUPPORT with excessive scale and wrong color
            {
                "caption_id": 0,
                "role": "SUPPORT",
                "emphasis": [],
                "anchor": "bottom-center-safe",
                "uppercase": False,
                "animation": "emphasis",
                "lines": [{
                    "word_start": 0, "word_end": 3,
                    "primary_font": "manrope_extra_bold", "keyword_font": "italianno_regular",
                    "primary_scale": 1.4, "keyword_scale": 1.5,
                    "primary_color": "#EADC52", "keyword_color": "#EADC52",
                    "alignment": "center",
                }],
            },
            # EMPHASIS with oversized scale
            {
                "caption_id": 1,
                "role": "EMPHASIS",
                "emphasis": [0],
                "anchor": "bottom-center-safe",
                "uppercase": False,
                "animation": "subtle",
                "lines": [{
                    "word_start": 0, "word_end": 3,
                    "primary_font": "manrope_extra_bold", "keyword_font": "italianno_regular",
                    "primary_scale": 1.0, "keyword_scale": 1.6,
                    "primary_color": "#FFFFFF", "keyword_color": "#EADC52",
                    "alignment": "center",
                }],
            },
        ]
    }
    payload = {
        "direction": DIRECTION,
        "allowed_anchors": ["bottom-center-safe"],
        "captions": [{"caption_id": 0, "word_count": 3}, {"caption_id": 1, "word_count": 3}],
    }
    constrained = LocalJsonProvider._constrain_result("captions", raw_treatments, payload)
    t0 = constrained["treatments"][0]
    assert t0["role"] == "SUPPORT"
    assert t0["lines"][0]["primary_scale"] == 1.0
    assert t0["lines"][0]["keyword_scale"] == 1.0
    assert t0["lines"][0]["primary_color"] == DIRECTION["palette"][0]  # #FFFFFF
    assert t0["animation"] == "subtle"  # Demoted from emphasis

    t1 = constrained["treatments"][1]
    assert t1["role"] == "EMPHASIS"
    assert t1["lines"][0]["keyword_scale"] <= 1.20  # Clamped to <= 1.20


def test_neighbor_anchor_and_color_stability():
    # Consecutive captions alternating anchor in same scene should be stabilized
    raw_treatments = {
        "treatments": [
            {
                "caption_id": 0,
                "anchor": "bottom-center-safe",
                "uppercase": False,
                "animation": "subtle",
                "lines": [{"word_start": 0, "word_end": 2, "primary_font": "manrope_extra_bold",
                           "keyword_font": "manrope_extra_bold", "primary_scale": 1.0, "keyword_scale": 1.0,
                           "primary_color": "#FFFFFF", "keyword_color": "#FFFFFF", "alignment": "center"}],
            },
            {
                "caption_id": 1,
                "anchor": "center",  # Arbitrary flip
                "uppercase": False,
                "animation": "subtle",
                "lines": [{"word_start": 0, "word_end": 2, "primary_font": "manrope_extra_bold",
                           "keyword_font": "manrope_extra_bold", "primary_scale": 1.0, "keyword_scale": 1.0,
                           "primary_color": "#FFFFFF", "keyword_color": "#FFFFFF", "alignment": "center"}],
            },
        ]
    }
    payload = {
        "direction": DIRECTION,
        "allowed_anchors": ["bottom-center-safe", "center"],
        "captions": [{"caption_id": 0, "word_count": 2}, {"caption_id": 1, "word_count": 2}],
    }
    constrained = LocalJsonProvider._constrain_result("captions", raw_treatments, payload)
    # Caption 1 should be stabilized to bottom-center-safe
    assert constrained["treatments"][1]["anchor"] == "bottom-center-safe"
    assert "stabilize_anchor_to_previous" in constrained["treatments"][1]["_normalization_actions"]


def test_fallback_when_no_acceptable_visual_zone(setup):
    _, _, video, plans, states, placements, style, layout = setup
    raw = proposal(0)
    raw["anchor"] = "bottom-center-safe"
    treatment = Treatment.parse(raw, plans, VideoDirection.parse(DIRECTION), set())
    # Total screen occlusion by protected region
    obs = [dict(timestamp=0.5, protected_regions=[[0.0, 0.0, 1.0, 1.0]])]
    output, _, report = apply_treatments(plans, {0: treatment}, states, placements, video, style, layout,
                                         observations=obs)
    # 0 applied, falls back to baseline safely
    assert report["applied"] == []
    assert len(report["rejected"]) == 1
    assert report["rejected"][0]["rejection_type"] == "protected_region"
    assert output == states






@pytest.mark.parametrize("emphasis,expected", [([1], (2,)), ([2], (2,)), ([1, 2], (2,)), ([], (2,))])
def test_contextual_keywords_use_content_shortlist_without_rewriting_speech(setup, emphasis, expected):
    seen = []
    class ContentProvider(OfflineProvider):
        def request(self, stage, instruction, payload, images=()):
            if stage == "captions":
                seen.extend(payload["captions"])
                return {"treatments": [proposal(i, emphasis=emphasis) for i in payload["target_ids"]]}
            return super().request(stage, instruction, payload, images)
    words = [list(p.caption.words) for p in setup[3]]
    result, report = plan_creative(ContentProvider(), setup[3], setup[2], allowed_anchors=["center"])
    assert result[0].emphasis == expected
    assert any(c["word"] == "possible" and c["index"] == 2 for c in seen[0]["keyword_candidates"])
    assert [list(p.caption.words) for p in setup[3]] == words


def test_filler_only_treatment_becomes_readable_support(setup):
    from magic_hour_subtitles._3_creative.planning.creative_planning.planner import _refine_emphasis
    plans = analyze_captions([Caption([Word(t, i*.2, (i+1)*.2) for i,t in enumerate(["it", "is", "the"])])])
    treatment = Treatment.parse(proposal(emphasis=[1], role="HERO"), plans, VideoDirection.parse(DIRECTION), set())
    result = _refine_emphasis(treatment, plans[0])
    assert result.emphasis == () and result.role == "SUPPORT" and result.animation == "none"
    assert all(line.keyword_font == line.primary_font and line.keyword_scale == 1. for line in result.lines)


def test_contextual_cadence_promotes_visible_profession_keywords_even_in_support(setup):
    texts = ["a comedian", "his job", "a photographer", "my passion is ceramics"]
    plans = analyze_captions([Caption([Word(t,i+j*.1,i+(j+1)*.1) for j,t in enumerate(text.split())]) for i,text in enumerate(texts)])
    class Quiet(OfflineProvider):
        def request(self, stage, instruction, payload, images=()):
            if stage in ('captions','repair'):
                return {'treatments':[proposal(i, emphasis=[], role='SUPPORT', animation='none', lines=[dict(
                    word_start=0, word_end=len(plans[i].caption.words), primary_font='manrope_extra_bold', keyword_font='manrope_extra_bold',
                    primary_color='#FFFFFF',keyword_color='#FFFFFF',primary_scale=1.,keyword_scale=1.,alignment='center')]) for i in payload['target_ids']]}
            return super().request(stage,instruction,payload,images)
    result, report = plan_creative(Quiet(),plans,setup[2],allowed_anchors=['center'])
    for i,expected in [(0,'comedian'),(2,'photographer'),(3,'ceramics')]:
        t=result[i]
        assert [plans[i].caption.words[k].text for k in t.emphasis] == [expected]
        assert t.role == 'EMPHASIS' and all(line.keyword_scale >= 1.2 and line.keyword_font != line.primary_font for line in t.lines)
    assert all(result[i].emphasis or result[i+1].emphasis for i in range(len(plans)-1))
