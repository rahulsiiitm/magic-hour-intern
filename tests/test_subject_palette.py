"""Model stubs exercise decisions; pixel fixtures remain real and deterministic."""
import base64
import colorsys
from dataclasses import replace
from io import BytesIO
from unittest.mock import Mock, patch

import pytest
from PIL import Image, ImageDraw

from magic_hour_subtitles._3_creative.palette.subject_palette import (
    _step_up_font_weight, apply_subject_accent, resolve_subject_palette,
    run_subject_palette, vivid_accent,
)
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles.core.models import (Caption, FontRole, LayoutConfig, PipelineConfig, RenderedWord,
                             StyleConfig, SubtitleState, VideoInfo, Word)
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def frame(color="#D82030"):
    image = Image.new("RGB", (100, 100), "#926F42")
    ImageDraw.Draw(image).rectangle((20, 20, 39, 39), fill=color)
    data = BytesIO()
    image.save(data, format="PNG")
    return "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()


def plans():
    return analyze_captions([Caption([Word("ASUS", 0, 1), Word("laptop", 1, 2)])])


def samples():
    return [dict(frame_id=i, timestamp=i*2, image=frame()) for i in range(2)]


class Provider:
    vision_model = "stub"
    events = []

    def check_availability(self):
        pass

    def request(self, stage, instruction, payload, images=(), **kwargs):
        if stage == "palette_subject":
            return dict(subject="ASUS", confidence=.95)
        if stage == "palette_observation":
            return {"description": "The ASUS product packaging has a red mark."}
        assert stage == "palette_selection"
        red = next(c for c in payload["candidates"] if c["color"].upper() == "#D82030")
        return dict(candidate_id=red["candidate_id"], confidence=.9, reason="Red product mark")


def test_llm_selects_measured_red():
    result = resolve_subject_palette(Provider(), plans(), samples(), default_accent="#9BD8FF")
    assert result["status"] == "applied"
    assert result["source"] == "llm_scene_palette"
    assert result["raw_accent"] == "#D82030"
    assert result["accent"] == vivid_accent("#D82030")
    assert len(result["evidence"]) == 1


def test_one_frame_with_measured_color_can_be_used():
    result = resolve_subject_palette(Provider(), plans(), samples()[:1], default_accent="#9BD8FF")
    assert result["status"] == "applied"
    assert result["raw_accent"] == "#D82030"


def test_selection_is_not_brand_color_hardcoded():
    class BlueProvider(Provider):
        def request(self, stage, instruction, payload, images=(), **kwargs):
            if stage == "palette_observation":
                return {"description": "The ASUS product packaging has a blue mark."}
            if stage == "palette_selection":
                assert "asus laptop" in payload["caption_phrases"][0].lower()
                blue = next(c for c in payload["candidates"] if c["color"].upper() == "#185BD0")
                return {"candidate_id": blue["candidate_id"], "confidence": .9,
                        "reason": "Blue product mark in the supplied scene"}
            return super().request(stage, instruction, payload, images, **kwargs)
    image = frame("#185BD0")
    result = resolve_subject_palette(BlueProvider(), plans(),
                                     [dict(frame_id=0, timestamp=1., image=image)],
                                     default_accent="#9BD8FF")
    assert result["status"] == "applied"
    assert result["raw_accent"] == "#185BD0"


def test_text_only_does_not_guess_brand_color():
    provider = Provider()
    provider.vision_model = ""
    result = resolve_subject_palette(provider, plans(), samples(), default_accent="#9BD8FF")
    assert result["status"] == "fallback"
    assert "Visual evidence unavailable" in result["fallback_reason"]


def test_subject_not_in_transcript_is_rejected():
    provider = Mock(vision_model="stub")
    provider.request.return_value = dict(subject="ROG", confidence=.99)
    result = resolve_subject_palette(provider, plans(), samples(), default_accent="#9BD8FF")
    assert result["status"] == "fallback"
    assert provider.request.call_count == 1


def test_llm_cannot_select_unmeasured_color():
    class WrongColor(Provider):
        def request(self, stage, instruction, payload, images=(), **kwargs):
            if stage == "palette_selection":
                return {"candidate_id": "invented-blue", "confidence": .99}
            return super().request(stage, instruction, payload, images, **kwargs)
    result = resolve_subject_palette(WrongColor(), plans(), samples(), default_accent="#9BD8FF")
    assert result["status"] == "fallback"
    assert "unmeasured" in result["fallback_reason"]


def test_disabled_vision_does_not_call_models(tmp_path):
    config = PipelineConfig(input_video=tmp_path/"in.mp4", output_video=tmp_path/"out.mp4",
                            style=StyleConfig(), layout=LayoutConfig(), ai_palette=True, ai_vision=False)
    with patch("magic_hour_subtitles._3_creative.palette.subject_palette.LocalJsonProvider") as provider:
        _, report = run_subject_palette(config, config.input_video, None, [], [], StyleConfig())
    provider.assert_not_called()
    assert "disabled" in report["fallback_reason"]


def test_explicit_preference_does_not_need_a_model(tmp_path):
    config = PipelineConfig(input_video=tmp_path/"in.mp4", output_video=tmp_path/"out.mp4",
                            style=StyleConfig(), layout=LayoutConfig(),
                            caption_accent_color="#E31B23", ai_palette=True)
    with patch("magic_hour_subtitles._3_creative.palette.subject_palette.LocalJsonProvider") as provider:
        _, report = run_subject_palette(config, config.input_video, None, [], [], StyleConfig())
    provider.assert_not_called()
    assert report["source"] == "user_override"
    assert report["accent"] == "#E31B23"


def test_accent_application_preserves_timing_positions_body_and_animation():
    style = StyleConfig(highlight_color="#9BD8FF",
        font_path=str(FONT_REGISTRY["space_grotesk_medium"].path),
        editorial_font_path=str(FONT_REGISTRY["space_grotesk_bold"].path))
    words = [RenderedWord("ASUS", 100, 200, font_role=FontRole.HIGHLIGHT, scale=.95,
                          visible_characters=2, resolved_color="#9BD8FF"),
             RenderedWord("laptop", 200, 200, resolved_color="#FFFFFF")]
    state = SubtitleState(rendered_words=words, start=1, end=2)
    result = apply_subject_accent([state], style, "#E31B23")[0]
    assert (result.start, result.end) == (1, 2)
    assert result.rendered_words[1] == words[1]
    assert (result.rendered_words[0].x, result.rendered_words[0].y,
            result.rendered_words[0].scale) == (words[0].x, words[0].y, words[0].scale)
    assert result.rendered_words[0].resolved_color == "#E31B23"
    assert result.rendered_words[0].resolved_font_path == str(FONT_REGISTRY["space_grotesk_bold"].path)
    assert result.rendered_words[0].resolved_weight_boost == 1
    assert not result.visual_style.black_glow_enabled
    assert not result.visual_style.optical_core_glow_enabled
    assert result.visual_style.outline_width == 0
    assert result.visual_style.outline_alpha == 0
    assert result.visual_style.shadow_alpha == 0


def test_font_weight_steps_up_within_the_same_bundled_family():
    medium = FONT_REGISTRY["space_grotesk_medium"]
    stepped_path, pixel_boost = _step_up_font_weight(medium.path)
    semibold = next(font for font in FONT_REGISTRY.values()
                    if not font.is_alias and font.family == medium.family and font.weight == 600)
    assert stepped_path == str(semibold.path)
    assert pixel_boost == 0

    bold_path, pixel_boost = _step_up_font_weight(FONT_REGISTRY["space_grotesk_bold"].path)
    assert bold_path == str(FONT_REGISTRY["space_grotesk_bold"].path)
    assert pixel_boost == 1


def test_renderer_weight_boost_expands_solid_glyph_without_outline():
    import numpy as np
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer

    path = str(FONT_REGISTRY["space_grotesk_bold"].path)
    style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_path=path, editorial_font_path=path,
        font_size=52, outline_width=0, outline_alpha=0, shadow_alpha=0,
        shadow_blur=0, white_glow_enabled=False, black_glow_enabled=False,
        optical_core_glow_enabled=False)
    renderer = SubtitleRenderer(VideoInfo(320, 240, 30, 2), style)
    word = RenderedWord("ASUS", 160, 120, font_role=FontRole.HIGHLIGHT,
        resolved_font_path=path, resolved_color="#FF1F3F")
    regular = renderer.render(SubtitleState(rendered_words=[word]))
    heavier = renderer.render(SubtitleState(rendered_words=[
        replace(word, resolved_weight_boost=1)]))
    assert np.count_nonzero(np.asarray(heavier)[:, :, 3]) > np.count_nonzero(np.asarray(regular)[:, :, 3])


@pytest.mark.parametrize("value", ["red", "#FFF", "#GG0000", "javascript:bad"])
def test_invalid_user_color_fails_early(value):
    with pytest.raises(ValueError):
        PipelineConfig(input_video="in.mp4", output_video="out.mp4", style=StyleConfig(),
                       layout=LayoutConfig(), caption_accent_color=value)


@pytest.mark.parametrize("manual", [False, True])
def test_real_pipeline_delivers_authoritative_accent_to_renderer(tmp_path, manual):
    from magic_hour_subtitles.pipeline import run_pipeline
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
    source = tmp_path / "source.mp4"
    source.write_bytes(b"stub input; ASR and frame sampling are mocked")
    config = PipelineConfig(input_video=source, output_video=tmp_path/"out.mp4",
        style=StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), layout=LayoutConfig(), content_category="product-tech", ai_palette=True, smart_placement=False,
        caption_accent_color="#E31B23" if manual else None)
    captured = []
    diagnostics = []
    words = [Word("ASUS", 0, .6), Word("laptop", .6, 1.2)]
    with patch("magic_hour_subtitles.pipeline.extract_audio"), patch("magic_hour_subtitles.pipeline.transcribe", return_value=words), \
         patch("magic_hour_subtitles.pipeline.align_words", return_value=words), \
         patch("magic_hour_subtitles._3_creative.palette.subject_palette.LocalJsonProvider", return_value=Provider()), \
         patch("magic_hour_subtitles._3_creative.palette.subject_palette.sample_frames", return_value=samples()), \
         patch("magic_hour_subtitles.pipeline.compose", side_effect=lambda **kw: captured.append(kw)):
        run_pipeline(config, video_info=VideoInfo(720, 1280, 30., 3.), diagnostics_callback=diagnostics.append)
    report = diagnostics[0].creative_diagnostics["subject_palette"]
    assert report["source"] == ("user_override" if manual else "llm_scene_palette")
    expected = "#E31B23" if manual else vivid_accent("#D82030")
    visual = diagnostics[0].creative_diagnostics["visual_style_plan"]
    assert visual["palette"]["accent"] == expected
    assert visual["edge"]["treatment"] == "none"
    assert visual["edge"]["width_px"] == 0
    assert visual["backing"]["black_glow_enabled"] is False
    assert visual["shadow"]["color_rgba"][3] == 0
    accent_words = [word for state in captured[0]["states"] for word in state.rendered_words
                    if word.font_role in (FontRole.HIGHLIGHT, FontRole.NUMERIC)]
    assert accent_words
    assert all(w.resolved_color == expected for w in accent_words)
    final = captured[0]["states"][-1]
    rendered = SubtitleRenderer(VideoInfo(720, 1280, 30., 3.), captured[0]["style"]).render(final)
    assert rendered.getbbox() is not None


def test_vivid_accent_uses_selected_hue_and_increases_brightness():
    source = "#A44B58"
    result = vivid_accent(source)
    rgb = lambda value: tuple(int(value[i:i + 2], 16) / 255 for i in (1, 3, 5))
    source_hue = colorsys.rgb_to_hsv(*rgb(source))[0]
    result_hue, result_saturation, result_value = colorsys.rgb_to_hsv(*rgb(result))
    assert abs(source_hue - result_hue) < .01
    assert result_saturation >= .87  # RGB quantization after HSV conversion
    assert result_value == 1.0
    assert vivid_accent("#185BD0").startswith("#")
    assert vivid_accent("#185BD0") != result
