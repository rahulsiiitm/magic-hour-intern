"""Deterministic draft -> finalization -> saved execution tests."""
from dataclasses import replace
import pytest
from magic_hour_subtitles.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import (
    compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan)
from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles._4_layout.temporal import trim_post_speech_tails_at_cuts
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def test_cut_trim_and_resolved_support_survive_finalization_and_serialization(tmp_path):
    video = VideoInfo(720, 1280, 30, 4)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"stable media identity")
    template = TEMPLATE_CATALOG["redline_kinetic"]
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    plans = analyze_captions([Caption([Word("A", .1, .5), Word("promise", .5, 1.)])])
    draft = compile_creative_plan(plans, video, style=style, layout=layout, template=template)
    plans, placements, style = creative_plan_to_layout_input(draft, plans, style)
    states = LayoutEngine(video, style, layout).build_dynamic_states(plans)
    states[-1] = replace(states[-1], end=2., visual_style=replace(style,
        backplate_enabled=True, backplate_alpha=95, outline_width=2, outline_alpha=155))
    states, trim = trim_post_speech_tails_at_cuts(states, plans, [1.2])
    assert trim and states[-1].end == 1.2
    final = finalize_creative_plan(draft, states=states, plans=plans, style=style, layout=layout,
        video_info=video, source_video=source,
        speech_provenance={"effective_model": "distil-large-v3", "effective_device": "cuda",
                           "recovery_windows": [[30., 45.6]]},
        safety={"cut_tail_trimming": {"cut_timestamps": [1.2], "trim_records": trim}})
    artifact = tmp_path / "plan.json"
    save_creative_plan(final, artifact)
    loaded = load_creative_plan(artifact)
    replay = build_states_from_creative_plan(loaded, video)
    assert replay == list(final.approved_states)
    assert replay[-1].end == 1.2
    assert replay[-1].visual_style.backplate_alpha == 95
    assert replay[-1].visual_style.outline_alpha == 155
    assert loaded.execution_safety["cut_tail_trimming"]["trim_records"] == trim
    assert loaded.provenance.diagnostics["speech"] == final.provenance.diagnostics["speech"]
    assert loaded.provenance.diagnostics["speech"]["effective_model"] == "distil-large-v3"


def test_launch_templates_are_manual_and_auto_has_no_catalog_dependency():
    import inspect
    import magic_hour_subtitles.pipeline
    # The orchestrator delegates to stage functions; check the whole module.
    source = inspect.getsource(magic_hour_subtitles.pipeline)
    assert "resolve_production_template(\n                content_style_profile" not in source
    assert "auto_template=" not in source


def test_occlusion_masks_and_decisions_roundtrip_without_raw_analysis(tmp_path):
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, OcclusionDecision
    from magic_hour_subtitles._3_creative.creative_plan_replay import compose_creative_plan
    from unittest.mock import Mock
    video = VideoInfo(720, 1280, 30, 4)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"stable source")
    template = TEMPLATE_CATALOG["redline_kinetic"]
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    plans = analyze_captions([Caption([Word("Evidence", .1, 1.)])])
    draft = compile_creative_plan(plans, video, style=style, layout=layout, template=template)
    plans, _, style = creative_plan_to_layout_input(draft, plans, style)
    mask = np.zeros((16, 9), np.uint8)
    mask[3:10, 2:7] = 255
    frame = FrameAnalysis(.5, 15, 9, 16, mask, None, None,
                          foreground_map=mask.copy(), person_confidence=.9, scene_cut=True)
    decision = OcclusionDecision(plans[0], True, .2, .1, "approved")
    final = finalize_creative_plan(draft, states=LayoutEngine(video, style, layout).build_dynamic_states(plans),
        plans=plans, style=style, layout=layout, video_info=video, source_video=source,
        compositor=dict(behind_subject=True, frame_analyses=[frame],
                        occlusion_decisions=[decision], mask_dilate=2, mask_blur=5))
    artifact = tmp_path / "plan.json"
    save_creative_plan(final, artifact)
    loaded = load_creative_plan(artifact)
    compositor = Mock()
    compose_creative_plan(loaded, source, tmp_path / "out.mp4", video, compose_fn=compositor)
    args = compositor.call_args.kwargs
    assert args["behind_subject"]
    assert np.array_equal(args["frame_analyses"][0].foreground_map, mask)
    assert args["frame_analyses"][0].gray_map is None
    assert args["occlusion_decisions"] == [decision]
    assert args["mask_dilate"] == 2 and args["mask_blur"] == 5


def _sealed_matte_plan(tmp_path, backend):
    video = VideoInfo(720, 1280, 30, 4)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"stable source")
    template = TEMPLATE_CATALOG["lime_words"]
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    plans = analyze_captions([Caption([Word("Evidence", .1, 1.)])])
    draft = compile_creative_plan(plans, video, style=style, layout=layout, template=template)
    plans, _, style = creative_plan_to_layout_input(draft, plans, style)
    final = finalize_creative_plan(draft, states=LayoutEngine(video, style, layout).build_dynamic_states(plans),
        plans=plans, style=style, layout=layout, video_info=video, source_video=source,
        compositor=dict(dense_person_matte=True, person_matte_backend=backend))
    artifact = tmp_path / "plan.json"
    save_creative_plan(final, artifact)
    return load_creative_plan(artifact), source, video


@pytest.mark.parametrize("backend", ["yolo", "sam2"])
def test_person_matte_replay_reruns_matte_once_and_fails_clearly_without_weights(tmp_path, monkeypatch, backend):
    """Lime is the documented replay exception: the compositor re-runs the matte."""
    from unittest.mock import Mock
    from magic_hour_subtitles._1_understanding import person_matte
    from magic_hour_subtitles._3_creative.creative_plan_io import MissingCreativePlanAssetError
    from magic_hour_subtitles._3_creative.creative_plan_replay import compose_creative_plan
    loaded, source, video = _sealed_matte_plan(tmp_path, backend)
    constructed = []
    monkeypatch.setattr(person_matte, "DensePersonMatte", lambda *a, **k: constructed.append(k))

    def compose_fn(**kwargs):
        # Stands in for compose(): it builds one matte per render when the plan says so.
        if kwargs.get("dense_person_matte"):
            person_matte.DensePersonMatte(kwargs["source_video"], backend=kwargs["person_matte_backend"])
    monkeypatch.setattr(person_matte, "missing_matte_weights", lambda b: [])
    compose_creative_plan(loaded, source, tmp_path / "out.mp4", video, compose_fn=compose_fn)
    assert constructed == [dict(backend=backend)]

    monkeypatch.setattr(person_matte, "missing_matte_weights", lambda b: ["yolo11n-seg.pt"])
    never = Mock()
    with pytest.raises(MissingCreativePlanAssetError, match=f"'{backend}' person matte.*yolo11n-seg.pt"):
        compose_creative_plan(loaded, source, tmp_path / "out.mp4", video, compose_fn=never)
    never.assert_not_called()
    assert len(constructed) == 1


def test_missing_matte_weights_lists_backend_files(monkeypatch, tmp_path):
    from magic_hour_subtitles._1_understanding import person_matte
    from magic_hour_subtitles.core import models
    monkeypatch.setattr(models, "resolve_bundled_reference", lambda name: str(tmp_path / name))
    assert person_matte.missing_matte_weights("yolo") == ["yolo11n-seg.pt"]
    assert person_matte.missing_matte_weights("sam2") == ["yolo11n-seg.pt", "sam2.1_hiera_large.pt", "BiRefNet-matting"]


def test_execution_payload_decodes_once_and_reads_stay_detached(tmp_path, monkeypatch):
    video = VideoInfo(720, 1280, 30, 4)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"stable media identity")
    template = TEMPLATE_CATALOG["redline_kinetic"]
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    plans = analyze_captions([Caption([Word("A", .1, .5), Word("promise", .5, 1.)])])
    draft = compile_creative_plan(plans, video, style=style, layout=layout, template=template)
    plans, _, style = creative_plan_to_layout_input(draft, plans, style)
    states = LayoutEngine(video, style, layout).build_dynamic_states(plans)
    final = finalize_creative_plan(draft, states=states, plans=plans, style=style, layout=layout,
                                   video_info=video, source_video=source)
    import json
    calls = []
    loads = json.loads
    monkeypatch.setattr(json, "loads", lambda text, *a, **k: (
        text is final.execution_payload and calls.append(1)) or loads(text, *a, **k))
    for _ in range(3):
        final.approved_states, final.execution_style, final.execution_layout
        final.execution_video_info, final.execution_compositor, final.execution_safety
    assert len(calls) == 1
    final.approved_states[0].start = -99.
    final.execution_compositor["injected"] = True
    assert final.approved_states[0].start != -99.
    assert "injected" not in final.execution_compositor
    assert replace(final, template_id=final.template_id)._parsed_execution is None


def test_font_changed_after_a_replay_is_rejected_on_the_next_read(tmp_path, monkeypatch):
    from magic_hour_subtitles._0_media import identity
    from magic_hour_subtitles._3_creative.creative_plan_io import MissingCreativePlanAssetError
    loaded, _source, _video = _sealed_matte_plan(tmp_path, "yolo")
    assert loaded.approved_states and loaded.execution_style
    monkeypatch.setattr(identity, "media_sha256", lambda path: "changed")
    with pytest.raises(MissingCreativePlanAssetError, match="font content changed"):
        loaded.execution_style
