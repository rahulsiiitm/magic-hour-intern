"""Final-region contrast support without palette, geometry or motion changes."""
from dataclasses import replace

import numpy as np
import pytest

from src._3_creative.style.readability import apply_local_readability_support
from src._3_creative.style.visual_style_plan import ContrastPolicy
from src._4_layout.layout import resolve_visual_config
from src._4_layout.text_measurement import measure_rendered_word_bounds
from src._5_render.renderer import SubtitleRenderer
from src.core.models import FrameAnalysis, LayoutConfig, RenderedWord, StyleConfig, SubtitleState, VideoInfo


VIDEO = VideoInfo(1280, 720, 30, 5)


def fixture(color="#FFFFFF", weight=0):
    style, _ = resolve_visual_config(VIDEO, StyleConfig(style_v3=True), LayoutConfig())
    style = replace(style, outline_width=0, outline_alpha=0, shadow_alpha=0,
                    shadow_blur=0, black_glow_enabled=False, optical_core_glow_enabled=False,
                    white_glow_enabled=False)
    word = RenderedWord("Readable", 600, 450, opacity=1, scale=1,
                        resolved_color=color, resolved_weight_boost=weight)
    state = SubtitleState([word], 1, 1.2, visual_style=style)
    return style, state


@pytest.mark.parametrize('luma,solid',[(35,False),(120,True),(160,True),(235,False)])
def test_difference_word_uses_a_solid_fill_only_when_inversion_loses_contrast(luma,solid):
    from src._3_creative.style.readability import resolve_difference_word_fills
    style,state=fixture()
    state=replace(state,rendered_words=[replace(state.rendered_words[0],resolved_blend_mode='difference')])
    gray=np.full((90,160),luma,np.uint8)
    frame=FrameAnalysis(1.,0,160,90,gray,gray,gray,gray_map=gray)
    result,records=resolve_difference_word_fills([state],style,VIDEO,[frame],
                                                [[(0,0,1280,720)]],ContrastPolicy())
    assert bool(records)==solid
    word=result[0].rendered_words[0]
    assert word.resolved_blend_mode==('normal' if solid else 'difference')
    if solid:
        assert word.resolved_color in ('#000000','#FFFFFF')
    assert result[0].start==state.start and result[0].end==state.end


def test_solid_fill_is_held_through_a_word_slide_instead_of_flickering():
    from src._3_creative.style.readability import resolve_difference_word_fills
    style,state=fixture()
    word=replace(state.rendered_words[0],resolved_blend_mode='difference',raw_start=1.,raw_end=2.)
    states=[replace(state,start=1.,end=1.2,rendered_words=[word]),
            replace(state,start=1.2,end=1.4,rendered_words=[replace(word,x=word.x+20)])]
    frames=[FrameAnalysis(t,0,160,90,None,None,None,gray_map=np.full((90,160),v,np.uint8))
            for t,v in ((1.,35),(1.2,130))]
    result,records=resolve_difference_word_fills(states,style,VIDEO,frames,
                                               [[(0,0,1280,720)]]*2,ContrastPolicy())
    assert len(records)==1
    assert len({s.rendered_words[0].resolved_color for s in result})==1
    assert all(s.rendered_words[0].resolved_blend_mode=='normal' for s in result)


def apply(gray, color="#FFFFFF", box=(0, 0, 1280, 720), weight=0, policy=None):
    style, state = fixture(color, weight)
    frame = FrameAnalysis(1, 30, 160, 90, None, None, None, gray_map=gray)
    result, evidence = apply_local_readability_support([state], style, VIDEO, [frame], [[box]], policy or ContrastPolicy())
    return state, result[0], evidence[0]


def test_white_on_dark_is_identical_including_raster():
    before, after, evidence = apply(np.full((90, 160), 30, np.uint8))
    assert after is before
    assert evidence["treatment"] == "unchanged"
    renderer = SubtitleRenderer(VIDEO, before.visual_style)
    assert renderer.render(before).tobytes() == renderer.render(after).tobytes()


@pytest.mark.parametrize("luma", [255, 235, 220])
def test_white_on_white_or_cream_resolves_bounded_existing_edge(luma):
    before, after, evidence = apply(np.full((90, 160), luma, np.uint8))
    assert evidence["treatment"] == "dark_edge"
    assert after.visual_style.outline_color == "#000000"
    assert 1 <= after.visual_style.outline_width <= 2
    assert 0 < after.visual_style.outline_alpha <= 220
    assert after.start == before.start and after.end == before.end
    assert replace(after.rendered_words[0], resolved_edge_alpha=None) == before.rendered_words[0]
    assert replace(after.visual_style, outline_width=before.visual_style.outline_width,
                   outline_color=before.visual_style.outline_color,
                   outline_alpha=before.visual_style.outline_alpha) == before.visual_style


def test_bright_accent_on_bright_background_keeps_subject_palette_and_weight():
    before, after, evidence = apply(np.full((90, 160), 250, np.uint8), "#FFCF40", weight=1)
    assert evidence["treatment"] == "dark_edge"
    assert after.rendered_words[0].resolved_color == "#FFCF40"
    assert after.visual_style.highlight_color == before.visual_style.highlight_color
    assert after.rendered_words[0].resolved_weight_boost == 1
    # Black edge must execute outside the heavier colored fill, not become yellow.
    image = SubtitleRenderer(VIDEO, after.visual_style).render(after)
    pixels = np.asarray(image)
    assert np.any((pixels[:, :, :3].max(axis=2) < 20) & (pixels[:, :, 3] > 0))


def test_mixed_region_does_not_hide_a_bright_patch_in_a_dark_average():
    gray = np.full((90, 160), 30, np.uint8)
    gray[:, :48] = 250
    before, after, evidence = apply(gray)
    assert evidence["poor_contrast_fraction"] == .3
    assert evidence["treatment"] == "dark_edge"
    assert after.visual_style.outline_width == 1


def test_whole_frame_brightness_does_not_override_actual_dark_caption_region():
    gray = np.full((90, 160), 255, np.uint8)
    gray[30:75, 50:100] = 30
    before, after, evidence = apply(gray, box=(400, 240, 800, 600))
    assert after is before
    assert evidence["local_luma_mean"] == 30


def test_support_respects_contrast_policy_and_missing_evidence():
    before, after, _ = apply(np.full((90, 160), 255, np.uint8), policy=ContrastPolicy(allow_edge_strengthening=False))
    assert after is before
    style, state = fixture()
    result, records = apply_local_readability_support([state], style, VIDEO, [], [[(1, 1, 100, 100)]], ContrastPolicy())
    assert result[0] is state
    assert records[0]["reason"] == "local_evidence_unavailable"


def test_layer4_measurement_and_supported_glyph_geometry_are_unchanged():
    style, state = fixture(weight=1)
    word = state.rendered_words[0]
    box = measure_rendered_word_bounds(style, word)
    _, after, _ = apply(np.full((90, 160), 255, np.uint8), box=box, weight=1)
    assert measure_rendered_word_bounds(after.visual_style, after.rendered_words[0]) == box
    assert [(w.x, w.y, w.scale, w.y_offset, w.text, w.font_role, w.resolved_font_path) for w in after.rendered_words] == [
        (w.x, w.y, w.scale, w.y_offset, w.text, w.font_role, w.resolved_font_path) for w in state.rendered_words]


def test_existing_dark_edge_and_tiny_highlight_remain_unchanged():
    gray = np.full((90, 160), 30, np.uint8)
    gray[:, :10] = 255
    before, after, _ = apply(gray)
    assert after is before
    style, state = fixture()
    style = replace(style, outline_color="#000000", outline_width=1, outline_alpha=200)
    state = replace(state, visual_style=style)
    frame = FrameAnalysis(1, 30, 160, 90, None, None, None, gray_map=np.full((90,160),255,np.uint8))
    result, _ = apply_local_readability_support([state], style, VIDEO, [frame], [[(0,0,1280,720)]], ContrastPolicy())
    assert result[0] is state


def test_long_hold_checks_later_local_background_without_moving_caption():
    style, state = fixture()
    state = replace(state, end=3)
    frames = [FrameAnalysis(t, 30, 160, 90, None, None, None,
                            gray_map=np.full((90, 160), luma, np.uint8))
              for t, luma in [(1, 30), (2.5, 245)]]
    result, records = apply_local_readability_support([state], style, VIDEO, frames,
                                                     [[(0, 0, 1280, 720)]], ContrastPolicy())
    assert records[0]["sample_timestamp"] == 2.5
    assert records[0]["treatment"] == "dark_edge"
    assert result[0].start == state.start and result[0].end == state.end
    assert replace(result[0].rendered_words[0], resolved_edge_alpha=None) == state.rendered_words[0]


def test_inactive_outline_alpha_does_not_exceed_support_bound():
    style, state = fixture()
    style = replace(style, outline_alpha=255, outline_width=0)
    state = replace(state, visual_style=style)
    frame = FrameAnalysis(1, 30, 160, 90, None, None, None,
                          gray_map=np.full((90, 160), 255, np.uint8))
    result, _ = apply_local_readability_support([state], style, VIDEO, [frame],
                                               [[(0, 0, 1280, 720)]], ContrastPolicy())
    assert 0 < result[0].visual_style.outline_alpha <= 220
