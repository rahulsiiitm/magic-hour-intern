"""Short-form routing and normal-pipeline regression checks (no model downloads)."""
from pathlib import Path
from unittest.mock import patch

import pytest

from magic_hour_subtitles.models import LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles.podcast_short_form import select_short_form_preset
from magic_hour_subtitles.style_profiles import ContentCategory, resolve_podcast_format


@pytest.mark.parametrize("category,duration,v3,manual,expected", [
    (ContentCategory.PODCAST_INTERVIEW, 19.733, True, None, "podcast-short-editorial"),
    (ContentCategory.TALKING_HEAD, 24.9, True, None, "podcast-short-editorial"),
    (ContentCategory.PODCAST_INTERVIEW, 60, True, None, "podcast-short-editorial"),
    (ContentCategory.PODCAST_INTERVIEW, 60.01, True, None, None),
    (ContentCategory.PRODUCT_TECH, 20, True, None, None),
    (ContentCategory.PODCAST_INTERVIEW, 20, False, None, None),
    (ContentCategory.PODCAST_INTERVIEW, 20, True, "clean-editorial", None),
])
def test_routing(category, duration, v3, manual, expected):
    podcast_format, _ = resolve_podcast_format(category, duration)
    result = select_short_form_preset(category, podcast_format, is_v3=v3, manual_preset=manual)
    assert (result.name.value if result else None) == expected


@pytest.mark.parametrize("category,expected", [
    (ContentCategory.PODCAST_INTERVIEW, "podcast-short-editorial"),
    (ContentCategory.TALKING_HEAD, "podcast-short-editorial"),
])
def test_pipeline_keeps_reference_style_out_of_generic_creative_director(tmp_path, category, expected):
    source = tmp_path / "input.mp4"
    source.touch()
    config = PipelineConfig(
        source, tmp_path / "output.mp4", StyleConfig(style_v3=True), LayoutConfig(),
        ai_creative=False, content_category=category, dynamic_captions=True, creative_style=True,
    )
    words = [Word("Anything", 0, .4), Word("is", .4, .6), Word("possible", .6, 1.2)]
    diagnostics = []
    with patch("magic_hour_subtitles.pipeline.extract_audio"), \
         patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
         patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
         patch("magic_hour_subtitles.pipeline.smart_placement_dependencies_available", return_value=False), \
         patch("magic_hour_subtitles.pipeline.sample_visual_intent") as creative_probe, \
         patch("magic_hour_subtitles.pipeline.compose") as compose:
        run_pipeline(config, video_info=VideoInfo(1280, 720, 30, 20), diagnostics_callback=diagnostics.append)
    result = diagnostics[0]
    assert result.caption_style_preset == expected
    assert result.caption_style_preset_source == "podcast-short-form"
    assert result.resolved_style.caption_enter_y_offset_ratio == 0
    assert result.resolved_style.white_glow_enabled is False
    assert Path(result.resolved_style.font_path).is_file()
    assert Path(result.resolved_style.editorial_font_path).is_file()
    creative_probe.assert_not_called()
    compose.assert_called_once()
    assert result.resolved_layout.position == "center"
    assert result.creative_diagnostics["planner_type"] == "podcast-short-editorial"
    assert all(p.placement.name == "center" for p in result.placement_plans)


@pytest.mark.parametrize("preset", ["podcast-short-editorial", "podcast-short-calligraphy", "podcast-short-signature"])
@pytest.mark.parametrize("size", [(1280, 720), (720, 1280)])
def test_editorial_render_bounds_timing_and_fixed_word_slots(preset, size):
    from magic_hour_subtitles.models import Caption
    from magic_hour_subtitles.caption_analysis import analyze_captions
    from magic_hour_subtitles.caption_style_presets import apply_caption_style_preset
    from magic_hour_subtitles.layout import resolve_visual_config
    from magic_hour_subtitles.podcast_short_form import build_editorial_states
    from magic_hour_subtitles.renderer import SubtitleRenderer

    video = VideoInfo(*size, 30, 8)
    base, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig(position="center", max_lines=2))
    style = apply_caption_style_preset(base, preset)
    plans = analyze_captions([Caption([Word(t, start + i * .35, start + (i + 1) * .35)
                                      for i, t in enumerate(text.split())])
                              for start, text in [(0, "anything is possible"), (2, "because nothing"), (4, "IS REAL"), (6, "your own reality")]])
    states, placements, treatments = build_editorial_states(plans, video, style, layout)
    renderer = SubtitleRenderer(video, style)
    slots = {}
    for state in states:
        assert state.visual_style is not None
        bbox = renderer.render(state).getbbox()
        if bbox:
            assert 0 <= bbox[0] < bbox[2] <= video.width
            assert 0 <= bbox[1] < bbox[3] <= video.height
        for word in state.rendered_words:
            assert state.start >= word.raw_start
            assert word.y_offset == 0
            slots.setdefault(word.raw_start, set()).add((word.x, word.y))
    assert all(len(positions) == 1 for positions in slots.values())
    assert [t["treatment"] for t in treatments] == ["impact", "script", "statement", "script"]
    assert all(p.placement.name == "center" for p in placements)
    # Inspect uncropped measured ink too: an image's bbox alone cannot detect
    # glyphs that were drawn outside the canvas and silently clipped.
    for treatment in treatments:
        assert len(treatment["composition"]["resolved_lines"]) <= 2
        left, top, right, bottom = treatment["visual_bbox"]
        assert 0 <= left < right <= video.width
        assert 0 <= top < bottom <= video.height
    assert states[0].visual_style.highlight_color == "#EADC52"
    assert any("possible" in w.text.lower() and w.text == w.text.upper()
               for s in states for w in s.rendered_words)


def test_per_caption_renderer_matches_direct_renderer():
    from dataclasses import replace
    from magic_hour_subtitles.models import Caption
    from magic_hour_subtitles.caption_analysis import analyze_captions
    from magic_hour_subtitles.caption_style_presets import apply_caption_style_preset
    from magic_hour_subtitles.layout import resolve_visual_config
    from magic_hour_subtitles.podcast_short_form import build_editorial_states
    from magic_hour_subtitles.renderer import SubtitleRenderer
    video = VideoInfo(1280, 720, 30, 3)
    base, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig(position="center"))
    style = apply_caption_style_preset(base, "podcast-short-editorial")
    plans = analyze_captions([Caption([Word("because", 0, .5), Word("nothing", .5, 1)])])
    states, _, _ = build_editorial_states(plans, video, style, layout)
    state = states[-1]
    dispatched = SubtitleRenderer(video, style).render(state)
    direct = SubtitleRenderer(video, state.visual_style).render(replace(state, visual_style=None))
    assert dispatched.tobytes() == direct.tobytes()
