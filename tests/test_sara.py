"""Sara (tscaps templates/sara) identity, reference grammar and sealed replay."""
from dataclasses import replace
from unittest.mock import patch

from PIL import Image

from src.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, Placement, RenderedWord, SubtitleState
from src._2_speech.caption_chunker import chunk_clause_char_blocks
from src._3_creative.motion.motion_style_plan import css_ease
from src._3_creative.style.template_registry import resolve_production_template, LAUNCH_TEMPLATE_IDS
from src._3_creative.style.caption_style_presets import apply_caption_style_preset
from src._3_creative.style.template_adaptation import (apply_template_execution_settings, adapt_template_plans,
                                                      hold_until_next)
from src._3_creative.style.balanced_row_treatments import balanced_width_rows
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.planning.creative_plan_compiler import (compile_creative_plan, creative_plan_to_layout_input,
                                                             finalize_creative_plan)
from src._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from src._3_creative.creative_plan_replay import build_states_from_creative_plan
from src._3_creative.typography.display_text import smart_punctuation
from src._3_creative.typography.typography import FONT_REGISTRY, shadow_padding
from src._4_layout.layout import LayoutEngine, resolve_visual_config, approve_execution_geometry
from src._5_render.renderer import SubtitleRenderer

TEXT = "You just pick the style you want. That's the whole thing, honestly, nothing else."


def words(text=TEXT, step=.42):
    return [Word(t, .3 + i * step, .3 + i * step + .36) for i, t in enumerate(text.split())]


def fixture(video=VideoInfo(720, 1280, 30, 8.)):
    template = resolve_production_template(explicit_template='sara').template
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    captions = chunk_clause_char_blocks(words(), min_chars=9, max_chars=34)
    return template, video, style, layout, analyze_captions(captions)


def test_identity_font_and_reference_values():
    template, video, style, layout, _ = fixture()
    assert 'sara' in LAUNCH_TEMPLATE_IDS and template.listed and template.version == 1
    face = FONT_REGISTRY[template.preset.primary_font]
    assert (face.family, face.weight, face.license) == ('IM Fell English', 400, 'OFL-1.1')
    assert template.preset.primary_font == template.preset.hero_font
    # 4.92cqh, -0.048em tracking, white text, 1.4x lifted words, at most 3 rows.
    assert style.font_size == round(1280 * .0492) and layout.min_scale == layout.max_scale == 1
    assert style.primary_tracking_em == -.048 and style.resolved_font_tracking
    assert style.font_color == '#FFFFFF' and template.preset.hero_color == '#FFFFFF'
    assert template.preset.hero_scale == 1.4 and layout.max_lines == 3
    # Glow stack in CSS order: shade, grey haze, bloom; no outline, core glow or backing.
    assert style.shadow_under_glow and style.white_glow_enabled and style.white_glow_alpha == 255
    assert style.black_glow_enabled and style.black_glow_color == (106, 106, 106)
    assert style.shadow_alpha == 128 and style.shadow_offset == round(63 * .084)
    assert not style.optical_core_glow_enabled and not style.backplate_enabled and style.outline_width == 0
    assert style.smart_punctuation and style.perceptual_word_offset_ms == 0
    # 160ms CSS-eased fade from zero at each word's onset; no scale or entrance.
    m = template.motion
    assert (m.word_reveal_duration_ms, m.reveal_opacity_start, m.reveal_easing) == (160., 0., 'css-ease')
    assert m.normal_reveal_scale == m.highlight_reveal_scale == 1 and not m.caption_enter_enabled
    assert template.reading_line_placement and template.reading_line_anchor == ('top', .62)
    assert template.clause_char_limits == (9, 34) and template.balanced_row_width_ratio == .6
    assert template.hold_gap_seconds == 1. and not template.kinetic_grammar and template.frame_exact_export


def test_clause_char_blocks_follow_reference_splitter():
    blocks = [c.text for c in chunk_clause_char_blocks(words(), min_chars=9, max_chars=34)]
    assert blocks == ['You just pick the style you want.', "That's the whole thing,", 'honestly,', 'nothing else.']
    long = words("one two three four five six seven eight nine ten eleven twelve thirteen")
    blocks = chunk_clause_char_blocks(long, min_chars=9, max_chars=34)
    assert [w for c in blocks for w in c.words] == long
    assert all(len(c.text) <= 34 for c in blocks) and len(blocks[-1].text) >= 9


def test_balanced_rows_greedy_count_then_equal_shares():
    # Greedy needs three rows at width 10; each split is closest to an equal share.
    assert balanced_width_rows([4, 4, 4, 4, 4, 4], 0., [True] * 6, 10, 3) == ((0, 2), (2, 4), (4, 6))
    # Capped at two rows; an attached token never starts a row.
    assert balanced_width_rows([4, 4, 4, 4, 4, 4], 0., [True] * 6, 10, 2) == ((0, 3), (3, 6))
    assert balanced_width_rows([6, 1, 6], 0., [True, False, True], 8, 3) == ((0, 2), (2, 3))
    assert balanced_width_rows([3, 3], 1., [True, True], 10, 3) == ((0, 2),)


def test_hold_until_next_is_gap_free():
    plans = analyze_captions([Caption(words("a b")), Caption([Word('c', 1.6, 1.9)]),
                              Caption([Word('d', 4., 4.2)])])
    held = hold_until_next(plans, 1., 4.8)
    assert [p.hold_until for p in held] == [1.6, 2.9, 4.8]
    assert [p.caption for p in held] == [p.caption for p in plans]


def test_css_ease_and_smart_punctuation():
    assert css_ease(0) == 0 and abs(css_ease(1) - 1) < 1e-9 and abs(css_ease(.5) - .8024) < 1e-3
    assert smart_punctuation("That's \"it\"...") == "That’s “it”…"


def test_rows_lift_and_sealed_replay(tmp_path):
    template, video, style, layout, plans = fixture()
    ranked = [replace(p, primary_span=(4,), hero_score=20.) if i == 0 else p for i, p in enumerate(plans)]
    with patch('src._3_creative.style.template_adaptation.resolve_phrase_prominence', return_value=ranked):
        adapted = adapt_template_plans(plans, template, style=style, layout=layout, video_info=video)
    assert adapted == adapt_template_plans(adapted, template, style=style, layout=layout, video_info=video)
    assert [p.caption for p in adapted] == [p.caption for p in plans]
    assert [w.scale for w in adapted[0].resolved_word_styles] == [1, 1, 1, 1, 1.4, 1, 1]
    for p in adapted:
        assert len(p.resolved_lines) <= 3
        assert [k for row in p.resolved_lines for k in row.indices] == list(range(len(p.caption.words)))
        assert {w.color for w in p.resolved_word_styles} == {'#FFFFFF'}
    draft = compile_creative_plan(adapted, video, style=style, layout=layout, template=template,
                                  is_normal_mode=False, is_creative_engine=True)
    adapted, _, style = creative_plan_to_layout_input(draft, adapted, style)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    sizes = [engine.measure_dynamic_caption(p) for p in adapted]
    assert all(w - 2 * shadow_padding(style) <= .6 * video.width + 1 for w, _ in sizes)
    states = engine.build_dynamic_states(adapted)
    states, _ = approve_execution_geometry(states, adapted, video, style, layout)
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'identity')
    final = finalize_creative_plan(draft, states=states, plans=adapted, style=style, layout=layout,
                                   video_info=video, source_video=source, composition=template.composition)
    path = tmp_path / 'sara.creative-plan.json'
    save_creative_plan(final, path)
    loaded = load_creative_plan(path)
    assert loaded.template_id == 'sara' and loaded.template_revision == 1
    assert build_states_from_creative_plan(loaded, video) == list(final.approved_states)
    # Words fade in from zero at their onset; the first state of a block is transparent.
    first = next(s for s in states if s.rendered_words)
    assert min(w.opacity for w in first.rendered_words) == 0.
    # Gap-free: each block's last state reaches the next block's first word.
    ends = {}
    for state in states:
        ends[state.rendered_words[0].raw_start] = max(ends.get(state.rendered_words[0].raw_start, 0), state.end)
    assert abs(max(ends.values()) - min(8., adapted[-1].caption.end + 1.)) < 1e-6


def test_reading_line_anchor_places_text_box_edge():
    from src._3_creative.placement.placement import PlacementPlanner
    from src._3_creative.style.presets import resolve_platform_safe_area
    video = VideoInfo(720, 1280, 30, 4.)
    plan = analyze_captions([Caption(words("Hello there"))])[0]
    planner = PlacementPlanner(video, LayoutConfig())
    placed = planner.plan_reading_line([plan], [], [(300, 200)], safe_area=resolve_platform_safe_area(None, 720, 1280),
                                       anchor=('top', .62), anchor_inset=30)
    assert placed[0].placement.y == round(.62 * 1280) - 30


def test_css_layer_order_keeps_bloom_white():
    template, video, style, _, _ = fixture(VideoInfo(400, 300, 30, 1.))
    state = SubtitleState([RenderedWord('Hi', 200, 150)], 0., 1.)
    rendered = SubtitleRenderer(video, style).render(state)
    legacy = SubtitleRenderer(video, replace(style, shadow_under_glow=False)).render(state)
    assert isinstance(rendered, Image.Image)
    # Soft glow pixels stay light: the bloom is not greyed by blurred
    # transparency (the grey haze sits beneath it).
    halo = [p for p in rendered.get_flattened_data() if 20 < p[3] < 160]
    assert halo and sorted(min(p[:3]) for p in halo)[len(halo) // 2] > 150
    assert rendered.tobytes() != legacy.tobytes()


def test_reading_line_ignores_full_bleed_background_planes():
    from src._1_understanding.occupancy.track import (OccupancyClass, OccupancyRegion, OccupancyTrack,
                                                      SCHEMA_VERSION, make_evidence)
    from src._3_creative.placement.placement import PlacementPlanner
    from src._3_creative.style.presets import resolve_platform_safe_area
    video = VideoInfo(720, 1280, 30, 4.)

    def region(rect):
        return OccupancyRegion(rect=rect, kind="modal", cls=OccupancyClass.COSTLY, confidence=.78,
                               t_start=0., t_end=4., detector_id="transient_card.v1", evidence=make_evidence())

    plan = analyze_captions([Caption(words("Hello there"))])[0]
    for rect, moved in (((0., .75, 1., 1.), False),       # desk: full width, off the bottom edge
                        ((.1, .75, .9, .9), True)):        # closed card: a real overlay
        track = OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(region(rect),))
        planner = PlacementPlanner(video, LayoutConfig(), occupancy_track=track)
        placed = planner.plan_reading_line([plan], [], [(300, 200)], safe_area=resolve_platform_safe_area(None, 720, 1280),
                                           anchor=('top', .62), anchor_inset=30)[0]
        assert (placed.placement.y != round(.62 * 1280) - 30) is moved
        assert planner.occupancy_track is track
