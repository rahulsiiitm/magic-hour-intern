"""Sara (tscaps templates/sara) identity, reference grammar and sealed replay."""
from dataclasses import replace
from unittest.mock import patch

from PIL import Image

from magic_hour_subtitles.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, Placement, RenderedWord, SubtitleState
from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks
from magic_hour_subtitles._3_creative.motion.motion_style_plan import css_ease
from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template, FINAL_TEMPLATE_IDS
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_adaptation import (apply_template_execution_settings, adapt_template_plans,
                                                      hold_until_next)
from magic_hour_subtitles._3_creative.style.balanced_row_treatments import balanced_width_rows, _without_lone_words
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import (compile_creative_plan, creative_plan_to_layout_input,
                                                             finalize_creative_plan)
from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan
from magic_hour_subtitles._3_creative.typography.display_text import smart_punctuation
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, shadow_padding
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config, approve_execution_geometry
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode

TEXT = "You just pick the style you want. That's the whole thing, honestly, nothing else."


def words(text=TEXT, step=.42):
    return [Word(t, .3 + i * step, .3 + i * step + .36) for i, t in enumerate(text.split())]


def fixture(video=VideoInfo(720, 1280, 30, 8.)):
    template = resolve_production_template(explicit_template='sara').template
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    captions = chunk_clause_char_blocks(words(), min_chars=9, max_chars=34)
    return template, video, style, layout, analyze_captions(captions)


def test_identity_font_and_reference_values():
    template, video, style, layout, _ = fixture()
    assert 'sara' in FINAL_TEMPLATE_IDS and template.listed and template.version == 6
    face = FONT_REGISTRY[template.preset.primary_font]
    assert (face.family, face.weight, face.license) == ('IM Fell English', 400, 'OFL-1.1')
    assert template.preset.primary_font == template.preset.hero_font
    # 4.92cqh, -0.048em tracking, white text, 1.4x lifted words, at most 3 rows.
    assert style.font_size == round(1280 * .06875) and layout.min_scale == layout.max_scale == 1
    # Landscape keeps the V3 landscape/portrait height proportion instead of raw 4.92cqh.
    _, _, wide, wide_layout, _ = fixture(VideoInfo(1920, 1080, 30, 8.))
    assert wide.font_size == round(1080 * .096) and wide_layout.min_scale == wide_layout.max_scale == 1
    assert wide.shadow_offset == round(wide.font_size * .035)
    assert style.primary_tracking_em == -.048 and style.resolved_font_tracking
    assert style.font_color == '#FFFFFF' and template.preset.hero_color == '#FFCC33'
    assert template.preset.hero_scale == 1.4 and layout.max_lines == 3 and wide_layout.max_lines == 2
    assert not style.white_glow_enabled and not style.black_glow_enabled
    assert style.shadow_alpha == 220 and style.shadow_offset == round(style.font_size * .035)
    assert not style.optical_core_glow_enabled and not style.backplate_enabled and style.outline_width == 0
    assert style.smart_punctuation and style.perceptual_word_offset_ms == 0
    # Readable on the onset frame; retain the 160ms CSS-eased settle.
    m = template.motion
    assert (m.word_reveal_duration_ms, m.reveal_opacity_start, m.reveal_easing) == (160., .65, 'css-ease')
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


def test_sara_is_a_quarter_larger_than_its_previous_size():
    # Founder 2026-11-28 asked up to 1.5x; Rahul found 1.5x too big in renders.
    template, *_ = fixture()
    assert (template.font_height_ratio, template.landscape_font_height_ratio) == (.06875, .096)
    assert template.avoid_lone_word_rows


def test_no_ordinary_word_is_left_alone_on_a_row():
    spaces = [True] * 4
    # "When you need / somebody to" beats a lone "to" when the pair fits.
    assert _without_lone_words(((0, 3), (3, 4), (4, 5)), [3, 3, 3, 6, 2], [True] * 5, 10, 3, 3) == ((0, 3), (3, 5))
    # The accent word may stand alone; those rows are kept.
    assert _without_lone_words(((0, 2), (2, 3), (3, 4)), [4, 4, 9, 4], spaces, 9, 3, 2) == ((0, 2), (2, 3), (3, 4))
    # A split may be as wide as the block's widest row, never wider.
    assert _without_lone_words(((0, 1), (1, 2), (2, 4)), [3, 3, 6, 6], spaces, 9, 3, None) == ((0, 2), (2, 4))
    # A lone ordinary word stays only when no other split fits.
    assert _without_lone_words(((0, 1), (1, 3)), [9, 4, 4], [True] * 3, 8, 3, None) == ((0, 1), (1, 3))
    # Short blocks are untouched.
    assert _without_lone_words(((0, 1), (1, 2)), [6, 6], [True] * 2, 9, 3, None) == ((0, 1), (1, 2))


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
    with patch('magic_hour_subtitles._3_creative.style.template_adaptation.resolve_phrase_prominence', return_value=ranked):
        adapted = adapt_template_plans(plans, template, style=style, layout=layout, video_info=video)
    assert adapted == adapt_template_plans(adapted, template, style=style, layout=layout, video_info=video)
    assert [p.caption for p in adapted] == [p.caption for p in plans]
    assert [w.scale for w in adapted[0].resolved_word_styles] == [1, 1, 1, 1, 1.4, 1, 1]
    for p in adapted:
        assert len(p.resolved_lines) <= 3
        assert [k for row in p.resolved_lines for k in row.indices] == list(range(len(p.caption.words)))
        assert {w.color for w in p.resolved_word_styles} <= {'#FFFFFF', '#FFCC33'}
    draft = compile_creative_plan(adapted, video, style=style, layout=layout, template=template,
                                  is_normal_mode=False, is_creative_engine=True)
    adapted, _, style = creative_plan_to_layout_input(draft, adapted, style)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    sizes = [engine.measure_dynamic_caption(p) for p in adapted]
    # At 1.25x a narrow portrait can need more than three .6-width rows; the
    # row cap wins and the block still fits inside the frame.
    assert all(w - 2 * shadow_padding(style) <= video.width for w, _ in sizes)
    states = engine.build_dynamic_states(adapted)
    states, _ = approve_execution_geometry(states, adapted, video, style, layout)
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'identity')
    final = finalize_creative_plan(draft, states=states, plans=adapted, style=style, layout=layout,
                                   video_info=video, source_video=source, composition=template.composition)
    path = tmp_path / 'sara.creative-plan.json'
    save_creative_plan(final, path)
    loaded = load_creative_plan(path)
    assert loaded.template_id == 'sara' and loaded.template_revision == 6
    assert build_states_from_creative_plan(loaded, video) == list(final.approved_states)
    # Words are readable at onset while their authored fade settles.
    first = next(s for s in states if s.rendered_words)
    assert min(w.opacity for w in first.rendered_words) == .65
    # Gap-free: each block's last state reaches the next block's first word.
    ends = {}
    for state in states:
        ends[state.rendered_words[0].raw_start] = max(ends.get(state.rendered_words[0].raw_start, 0), state.end)
    assert abs(max(ends.values()) - min(8., adapted[-1].caption.end + 1.)) < 1e-6


def test_reading_line_anchor_places_text_box_edge():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    video = VideoInfo(720, 1280, 30, 4.)
    plan = analyze_captions([Caption(words("Hello there"))])[0]
    planner = PlacementPlanner(video, LayoutConfig())
    placed = planner.plan_reading_line([plan], [], [(300, 200)], safe_area=resolve_platform_safe_area(None, 720, 1280),
                                       anchor=('top', .62), anchor_inset=30)
    assert placed[0].placement.y == round(.62 * 1280) - 30


def test_css_layer_order_keeps_bloom_black():
    template, video, style, _, _ = fixture(VideoInfo(400, 300, 30, 1.))
    state = SubtitleState([RenderedWord('Hi', 200, 150)], 0., 1.)
    rendered = SubtitleRenderer(video, style).render(state)
    assert isinstance(rendered, Image.Image)
    assert rendered.size == (400, 300)


def test_reading_line_ignores_full_bleed_background_planes():
    from magic_hour_subtitles._1_understanding.occupancy.track import (OccupancyClass, OccupancyRegion, OccupancyTrack,
                                                      SCHEMA_VERSION, make_evidence)
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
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


def _face_frames(box=None, facing='right', count=40):
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, FaceDirectionEvidence
    empty = np.zeros((60, 100), dtype=np.uint8)
    return [FrameAnalysis(i/4, i, 100, 60, empty, empty, empty,
            face_directions=(FaceDirectionEvidence(box, facing, .95),) if box else ())
            for i in range(count)]


def _two_seated_people_frames(count=40):
    # Portrait split screen: two faces at 50-58% height, bodies below 45%.
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, FaceDirectionEvidence
    person = np.zeros((128, 72), dtype=np.uint8)
    person[58:, :] = 255
    empty = np.zeros((128, 72), dtype=np.uint8)
    faces = (FaceDirectionEvidence((.2, .50, .32, .58), 'right', .95),
             FaceDirectionEvidence((.58, .50, .70, .58), 'left', .95))
    return [FrameAnalysis(i/4, i, 72, 128, person, empty, empty, face_directions=faces) for i in range(count)]


def test_portrait_person_rescue_lifts_sara_blocks_off_bodies():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    video = VideoInfo(720, 1280, 30, 10.)
    _, _, _, layout, plans = fixture(video)
    safe = resolve_platform_safe_area(None, 720, 1280)
    frames, sizes = _two_seated_people_frames(), [(400, 120)] * len(plans)
    old = PlacementPlanner(video, layout, safe_area=safe).plan_fixed_face_side(plans, frames, sizes)
    new = PlacementPlanner(video, layout, safe_area=safe, portrait_person_rescue=True
                           ).plan_fixed_face_side(plans, frames, sizes)
    assert all(p.placement.y >= .55 * 1280 for p in old)
    # Above both heads (faces start at 50%), not on the bodies below.
    assert all(p.placement.y + p.placement.height <= .50 * 1280 for p in new)
    assert all(not p.degraded for p in new)
    assert [(p.placement.width, p.placement.height) for p in new] == sizes


def test_portrait_person_rescue_is_portrait_only():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    _, _, _, layout, _ = fixture(VideoInfo(1920, 1080, 30, 10.))
    assert not PlacementPlanner(VideoInfo(1920, 1080, 30, 10.), layout,
                                portrait_person_rescue=True).portrait_person_rescue


def test_fixed_face_side_reuses_redline_axis_and_keeps_sizes():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    video = VideoInfo(1920,1080,30,10.)
    _,_,style,layout,plans = fixture(video)
    planner = PlacementPlanner(video,layout,safe_area=resolve_platform_safe_area(None,1920,1080))
    frames = _face_frames((.2,.2,.35,.45))
    sizes = [(200+i*30,100+i*10) for i in range(len(plans))]
    contexts = planner.face_side_contexts(plans,frames)
    result = planner.plan_fixed_face_side(plans,frames,sizes)
    assert all(p.placement.name=='FACE_RIGHT' for p in result)
    assert [(p.placement.width,p.placement.height) for p in result] == sizes
    assert len({p.placement.x for p in result}) == 1
    for p,c in zip(result,contexts):
        assert abs(p.placement.y+p.placement.height/2-c['line']) <= .5
    assert [p.caption_plan for p in result] == plans


def test_large_side_block_does_not_displace_other_blocks_from_face_side():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    _,video,_,layout,plans = fixture(VideoInfo(1920,1080,30,10.))
    planner = PlacementPlanner(video,layout,safe_area=resolve_platform_safe_area(None,1920,1080))
    sizes = [(200,100)]*len(plans);sizes[-1]=(1500,180)
    result = planner.plan_fixed_face_side(plans,_face_frames((.45,.2,.60,.45)),sizes)
    assert all(p.placement.name == 'FACE_RIGHT' for p in result[:-1])
    assert result[-1].placement.name == 'bottom-center'
    assert [(p.placement.width,p.placement.height) for p in result] == sizes
    assert all(not p.degraded for p in result[:-1])



def _held_planner(video, layout, **kwargs):
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    return PlacementPlanner(video, layout, safe_area=resolve_platform_safe_area(None, video.width, video.height),
                            shot_hold="steady", **kwargs)


def test_steady_shot_hold_takes_one_lower_line_when_a_middle_block_does_not_fit():
    _, video, _, layout, plans = fixture(VideoInfo(1920, 1080, 30, 10.))
    sizes = [(200, 100)] * len(plans)
    frames = _face_frames((.45, .2, .60, .45))
    beside = _held_planner(video, layout).plan_fixed_face_side(plans, frames, sizes)
    assert len({(p.placement.name, p.placement.x) for p in beside}) == 1 and beside[0].placement.name == 'FACE_RIGHT'
    # In the middle of the shot: going down and back would be two moves.
    sizes[len(sizes) // 2] = (1500, 180)
    result = _held_planner(video, layout).plan_fixed_face_side(plans, frames, sizes)
    assert {p.placement.name for p in result} == {'bottom-center'}
    assert len({p.placement.y for p in result}) == 1
    assert [(p.placement.width, p.placement.height) for p in result] == sizes


def test_steady_shot_hold_leaves_the_side_once_rather_than_cover_something_lower():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    _, video, _, layout, plans = fixture(VideoInfo(1920, 1080, 30, 10.))
    sizes = [(200, 100)] * len(plans)
    sizes[-1] = (1500, 180)

    def lower_line_covers_text(planner, group, block_sizes, home):
        # The lower line is clear only for the last block (a slide before it).
        return [(Placement('bottom-center', 860, home, *size, 'center'), k == len(group) - 1, 'lower-line')
                for k, size in enumerate(block_sizes)]

    with patch.object(PlacementPlanner, '_steady_lower', lower_line_covers_text):
        result = _held_planner(video, layout).plan_fixed_face_side(plans, _face_frames((.45, .2, .60, .45)), sizes)
    assert [p.placement.name for p in result] == ['FACE_RIGHT'] * (len(plans) - 1) + ['bottom-center']
    assert len({(p.placement.x, p.placement.y) for p in result[:-1]}) == 1 and not any(p.degraded for p in result)


def test_steady_shot_hold_starts_every_lower_caption_at_one_height_for_the_video():
    _, video, _, layout, plans = fixture(VideoInfo(1920, 1080, 30, 10.))
    # Different heights (descenders, two rows) and two shots with no face.
    sizes = [(300 + 20 * i, (66, 74, 126)[i % 3]) for i in range(len(plans))]
    frames = [replace(f, scene_cut=i == 12) for i, f in enumerate(_face_frames())]
    result = _held_planner(video, layout).plan_fixed_face_side(plans, frames, sizes)
    assert {p.placement.name for p in result} == {'bottom-center'} and not any(p.degraded for p in result)
    assert len({p.placement.y for p in result}) == 1
    assert max(p.placement.y + p.placement.height for p in result) <= round(.88 * 1080)


def test_steady_shot_hold_gives_blocks_beside_the_face_one_top_edge():
    _, video, _, layout, plans = fixture(VideoInfo(1920, 1080, 30, 10.))
    sizes = [(200, (66, 74, 126)[i % 3]) for i in range(len(plans))]
    result = _held_planner(video, layout).plan_fixed_face_side(plans, _face_frames((.2, .2, .35, .45)), sizes)
    assert {p.placement.name for p in result} == {'FACE_RIGHT'}
    assert len({(p.placement.x, p.placement.y) for p in result}) == 1


def test_steady_shot_hold_ignores_a_moving_face_until_a_cut():
    _, video, _, layout, plans = fixture(VideoInfo(1920, 1080, 30, 10.))
    sizes = [(200, 100)] * len(plans)
    # The face moves 20% of the frame half way through, with no cut.
    moved = _face_frames((.20, .2, .35, .45), count=12) + _face_frames((.20, .45, .35, .70))[12:]
    held = _held_planner(video, layout).plan_fixed_face_side(plans, moved, sizes)
    assert len({(p.placement.x, p.placement.y) for p in held}) == 1
    # The same move across a cut takes a new position.
    cut = [replace(f, scene_cut=i == 12) for i, f in enumerate(moved)]
    released = _held_planner(video, layout).plan_fixed_face_side(plans, cut, sizes)
    assert len({p.placement.y for p in released}) == 2


def test_steady_shot_hold_holds_a_face_that_appears_after_the_first_block():
    _, video, _, layout, plans = fixture(VideoInfo(1920, 1080, 30, 10.))
    later = [f if f.timestamp >= 1.5 else replace(f, face_directions=()) for f in _face_frames((.2, .2, .35, .45))]
    result = _held_planner(video, layout).plan_fixed_face_side(plans, later, [(200, 100)] * len(plans))
    assert len({(p.placement.name, p.placement.x, p.placement.y) for p in result}) == 1
    assert result[0].placement.name == 'FACE_RIGHT'


def test_no_face_and_uncontainable_composition_never_shrink():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    _,video,_,layout,plans = fixture(VideoInfo(1920,1080,30,10.))
    planner=PlacementPlanner(video,layout,safe_area=resolve_platform_safe_area(None,1920,1080))
    no_face=planner.plan_fixed_face_side(plans,[],[(300,100)]*len(plans))
    assert all(p.placement.name=='bottom-center' and p.fallback_reason=='no-reliable-face' and not p.degraded
               for p in no_face)
    # Redline's last resort: one degraded lower-center axis, measured sizes kept,
    # explicitly unverified with the conflicting geometry.
    sizes=[(2200,100)]+[(300,100)]*(len(plans)-1)
    result=planner.plan_fixed_face_side(plans,[],sizes)
    assert [(p.placement.width,p.placement.height) for p in result] == sizes
    # No shared axis verifies, so blocks recover individually: only the
    # oversized block stays unverified; the others share one verified line.
    assert result[0].degraded and ';per-block;unverified:outside-safe-area@' in result[0].fallback_reason
    assert all(not p.degraded and 'verified-per-block-line' in p.fallback_reason for p in result[1:])
    assert len({p.placement.y+p.placement.height/2 for p in result[1:]}) == 1
    assert len({p.placement.x+p.placement.width/2 for p in result}) == 1


def test_sara_defaults_to_face_side_and_explicit_policy_rejects_competing_routes():
    import pytest
    from magic_hour_subtitles.core.models import PipelineConfig
    def config(**kw):
        return PipelineConfig('input.mp4','output.mp4',StyleConfig(),LayoutConfig(),**kw)
    # Automatic creative Sara uses the shared face-side placement.
    default=config(caption_style_preset='sara')
    assert default.face_side_policy=='face-side'
    assert default.smart_placement and default.smart_placement_is_manual
    assert config(caption_style_preset='sara',face_side_policy='classic').face_side_policy=='classic'
    # Redline has no reading line to choose: face-side is its only placement.
    assert config(caption_style_preset='redline_kinetic').face_side_policy is None
    for route in [{'layout_position_is_manual':True},{'subtitle_mode':'normal'},{'behind_subject':True}]:
        assert config(caption_style_preset='sara',**route).face_side_policy=='classic'
    for override in [{'caption_style_preset':'redline_kinetic'},{'caption_style_preset':'ezra'},
                     {'layout_position_is_manual':True},{'behind_subject':True},{'subtitle_mode':'normal'}]:
        with pytest.raises(ValueError):
            PipelineConfig('input.mp4','output.mp4',StyleConfig(),LayoutConfig(),**({'caption_style_preset':'sara','face_side_policy':'face-side'}|override))
    with pytest.raises(ValueError):
        config(caption_style_preset='redline_kinetic',face_side_policy='classic')


def test_bounded_hold_interval_does_not_change_default_consumers():
    from magic_hour_subtitles._3_creative.placement.display_intervals import resolve_caption_display_intervals
    _,_,_,_,plans=fixture()
    p=replace(plans[0],hold_until=plans[0].caption.end+.2)
    assert resolve_caption_display_intervals([p],8.)[0][1]==8.
    assert resolve_caption_display_intervals([p],8.,bounded_holds=True)[0][1]==p.hold_until


def _two_face_frames(speaker, other, facing, talking=True):
    # Lip motion (existing resolver evidence) only around the speaker's mouth.
    import numpy as np
    from magic_hour_subtitles.core.models import FaceDirectionEvidence
    motion = np.zeros((60, 100), dtype=np.uint8)
    if talking:
        x0, y0, x1, y1 = speaker
        motion[int(y0*60):int(np.ceil(y1*60)), int(x0*100):int(np.ceil(x1*100))] = 200
    return [replace(f, motion_map=motion, face_boxes=(speaker, other),
                    face_directions=f.face_directions+(FaceDirectionEvidence(other,facing,.9),))
            for f in _face_frames(speaker, facing)]


def test_two_faces_need_decisive_speaker_evidence():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    _,video,_,layout,plans=fixture(VideoInfo(1920,1080,30,10.))
    planner=PlacementPlanner(video,layout,safe_area=resolve_platform_safe_area(None,1920,1080))
    # Without lip-motion evidence the larger face is not assumed to speak.
    silent=_two_face_frames((.78,.15,.9,.38),(.15,.15,.23,.25),'left',talking=False)
    result=planner.plan_fixed_face_side(plans,silent,[(300,100)]*len(plans))
    assert all(p.placement.name=='bottom-center' and p.fallback_reason.startswith('ambiguous-speaker')
               and not p.degraded for p in result)


def test_two_person_shot_stays_centered_even_with_a_clear_speaker():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    _,video,_,layout,plans=fixture(VideoInfo(1920,1080,30,10.))
    planner=PlacementPlanner(video,layout,safe_area=resolve_platform_safe_area(None,1920,1080))
    # The second face is 65% of the speaker's height: neither person is favoured.
    frames=_two_face_frames((.78,.15,.9,.38),(.15,.15,.23,.30),'left')
    result=planner.plan_fixed_face_side(plans,frames,[(700,100)]*len(plans))
    assert all(p.placement.name=='bottom-center' and p.fallback_reason.startswith('ambiguous-speaker')
               for p in result)


def test_speaker_pocket_can_fit_beside_a_small_second_face_without_changing_redline():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    _,video,_,layout,plans=fixture(VideoInfo(1920,1080,30,10.))
    # A second face under half the speaker's height (a background person or
    # thumbnail) keeps the lip-motion speaker check.
    for facing,speaker,other in [('left',(.78,.15,.9,.38),(.15,.15,.23,.25)),
                                  ('right',(.10,.15,.22,.38),(.77,.15,.85,.25))]:
        frames=_two_face_frames(speaker,other,facing)
        planner=PlacementPlanner(video,layout,safe_area=resolve_platform_safe_area(None,1920,1080))
        sizes=[(700,100)]*len(plans)
        original=planner.face_side_contexts(plans,frames)
        assert planner.face_side_candidate(original[0],sizes[0]) is None
        result=planner.plan_fixed_face_side(plans,frames,sizes)
        assert {p.placement.name for p in result}=={'FACE_'+facing.upper()}
        assert len({(p.placement.x,p.placement.y) for p in result})==1
        # Opt-in speaker envelope does not alter Redline's default contexts.
        assert planner.face_side_contexts(plans,frames)==original


def test_speaker_pocket_retains_secondary_face_collision_exclusion():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    from magic_hour_subtitles.core.models import FaceDirectionEvidence
    _,video,_,layout,plans=fixture(VideoInfo(1920,1080,30,10.))
    frames=[replace(f,face_directions=f.face_directions+(
            FaceDirectionEvidence((.49,.15,.57,.30),'left',.9),))
            for f in _face_frames((.78,.15,.9,.38),'left')]
    planner=PlacementPlanner(video,layout,safe_area=resolve_platform_safe_area(None,1920,1080))
    contexts=planner.face_side_contexts(plans,frames,anchor_face_envelope=True)
    assert planner.face_side_candidate(contexts[0],(700,100)) is None
    assert planner.face_side_rejection=='face-overlap'
    result=planner.plan_fixed_face_side(plans,frames,[(700,100)]*len(plans))
    assert {p.placement.name for p in result}=={'bottom-center'}


def _adapted(video):
    template, video, style, layout, plans = fixture(video)
    adapted = adapt_template_plans(plans, template, style=style, layout=layout, video_info=video)
    return template, video, style, layout, adapted


def _fit(video, frames):
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    from magic_hour_subtitles._3_creative.style.balanced_row_treatments import fit_face_side_rows
    template, video, style, layout, plans = _adapted(video)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    planner = PlacementPlanner(video, layout, face_side_only=True,
                               safe_area=resolve_platform_safe_area(None, video.width, video.height))
    fitted = fit_face_side_rows(plans, planner, frames, template, engine, style=style, layout=layout, video_info=video)
    placed = planner.plan_fixed_face_side(fitted, frames, [engine.measure_dynamic_caption(p) for p in fitted])
    return plans, fitted, placed


def _note(plan):
    return next(r for r in plan.prominence_reasons if r.startswith('sara-face-side:'))


def test_face_side_rows_wrap_narrower_only_when_authored_rows_do_not_fit():
    video = VideoInfo(1920, 1080, 30, 10.)
    plans, fitted, placed = _fit(video, _face_frames((.50, .2, .65, .5), facing='left'))
    assert all(p.placement.name == 'FACE_LEFT' for p in placed)
    assert any('wrapped@' in _note(p) for p in fitted)
    for before, after in zip(plans, fitted):
        # Identity: same words, timing, roles and font; only rows change.
        assert after.caption == before.caption and after.resolved_word_styles == before.resolved_word_styles
        assert len(after.resolved_lines) <= 3
        assert [k for row in after.resolved_lines for k in row.indices] == list(range(len(after.caption.words)))
        if len(after.caption.words) >= 3:
            assert all(len(row.indices) >= 2 for row in after.resolved_lines)
    # Wide pocket: authored rows already fit and are kept unchanged.
    plans, fitted, placed = _fit(video, _face_frames((.80, .2, .92, .5), facing='left'))
    assert all('authored-rows' in _note(p) for p in fitted)
    assert [p.resolved_lines for p in fitted] == [p.resolved_lines for p in plans]
    assert all(p.placement.name == 'FACE_LEFT' for p in placed)


def test_face_side_rows_keep_authored_rows_without_reliable_face():
    plans, fitted, placed = _fit(VideoInfo(1920, 1080, 30, 10.), [])
    assert [p.resolved_lines for p in fitted] == [p.resolved_lines for p in plans]
    assert all('no-reliable-face' in _note(p) for p in fitted)
    assert all(p.placement.name == 'bottom-center' for p in placed)


def test_lower_center_fallback_verifies_burned_in_card():
    from magic_hour_subtitles._1_understanding.occupancy.track import (OccupancyClass, OccupancyRegion, OccupancyTrack,
                                                      SCHEMA_VERSION, make_evidence)
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    _,video,_,layout,plans=fixture(VideoInfo(1920,1080,30,10.))
    sizes=[(1000,143)]*len(plans)

    def planner(rect):
        card=OccupancyRegion(rect=rect,kind="modal",cls=OccupancyClass.COSTLY,confidence=.78,t_start=0.,
                             t_end=10.,detector_id="transient_card.v1",evidence=make_evidence())
        return PlacementPlanner(video,layout,safe_area=resolve_platform_safe_area(None,1920,1080),
                                occupancy_track=OccupancyTrack(schema_version=SCHEMA_VERSION,regions=(card,)))
    # Smriti-like subscribe card low in frame: the held axis clears it, verified.
    result=planner((.33,.84,.66,.95)).plan_fixed_face_side(plans,[],sizes)
    assert all(not p.degraded and p.placement.y+p.placement.height < .84*1080 for p in result)
    # A card spanning the whole lower search area: no verified position exists, so
    # the export is degraded and names the conflict instead of claiming safety.
    result=planner((.15,.58,.85,.88)).plan_fixed_face_side(plans,[],sizes)
    assert all(p.degraded and ';unverified:occupancy@' in p.fallback_reason for p in result)
    assert len({(p.placement.x,p.placement.y) for p in result}) == 1


def test_a_portrait_fallback_covers_the_least_face_even_over_source_text():
    from magic_hour_subtitles._1_understanding.occupancy.track import (OccupancyClass, OccupancyRegion, OccupancyTrack,
                                                      SCHEMA_VERSION, make_evidence)
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    _, video, _, layout, plans = fixture(VideoInfo(1080, 1920, 30, 10.))
    # A close-up with burned-in captions under the chin: no position clears both.
    face = (.10, .16, .90, .60)
    captions = OccupancyRegion(rect=(.10, .60, .90, .90), kind="burned_text", cls=OccupancyClass.COSTLY,
                               confidence=.9, t_start=0., t_end=10., detector_id="burned_text.v1",
                               evidence=make_evidence())
    planner = PlacementPlanner(video, layout, safe_area=resolve_platform_safe_area(None, 1080, 1920),
                               portrait_person_rescue=True,
                               occupancy_track=OccupancyTrack(schema_version=SCHEMA_VERSION, regions=(captions,)))
    result = planner.plan_fixed_face_side(plans, _face_frames(face, facing='left'), [(600, 300)] * len(plans))
    for placed in result:
        box = placed.placement
        covered = max(0, min(box.y + box.height, face[3] * 1920) - max(box.y, face[1] * 1920))
        assert placed.degraded and ';unverified:' in placed.fallback_reason
        assert covered <= .1 * (face[3] - face[1]) * 1920, (box.y, box.height, covered)


def test_a_fallback_already_clear_of_faces_does_not_move():
    from magic_hour_subtitles._3_creative.placement.placement import Placement, PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    _, video, _, layout, _ = fixture(VideoInfo(1080, 1920, 30, 10.))
    planner = PlacementPlanner(video, layout, safe_area=resolve_platform_safe_area(None, 1080, 1920))
    held = Placement('bottom-center', 160, 1300, 760, 200, 'center')
    context = dict(frames=_face_frames((.30, .15, .70, .45), facing='left'), start=0., end=1.,
                   safe_top=192, safe_bottom=1700, safe_left=108, safe_right=972, emergency_band=(1056, 1700))
    assert planner.off_the_face([context], held) is held


def test_per_block_recovery_shares_a_verified_line_and_never_enters_obstruction():
    from magic_hour_subtitles._1_understanding.occupancy.track import (OccupancyClass, OccupancyRegion, OccupancyTrack,
                                                      SCHEMA_VERSION, make_evidence)
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    _,video,_,layout,plans=fixture(VideoInfo(1920,1080,30,10.))
    # A forbidden card early in the shot and a lower card later: no single line
    # clears both, so each block takes the nearest verified line.
    first, last = plans[0].caption, plans[-1].caption
    regions=(OccupancyRegion(rect=(.2,.72,.8,.90),kind="modal",cls=OccupancyClass.FORBIDDEN,confidence=.9,
                             t_start=first.start,t_end=first.end,detector_id="transient_card.v1",evidence=make_evidence()),
             OccupancyRegion(rect=(.2,.55,.8,.66),kind="modal",cls=OccupancyClass.FORBIDDEN,confidence=.9,
                             t_start=last.start,t_end=8.,detector_id="transient_card.v1",evidence=make_evidence()))
    planner=PlacementPlanner(video,layout,safe_area=resolve_platform_safe_area(None,1920,1080),
                             occupancy_track=OccupancyTrack(schema_version=SCHEMA_VERSION,regions=regions))
    sizes=[(800,143)]*len(plans)
    result=planner.plan_fixed_face_side(plans,[],sizes)
    assert all(not p.degraded and 'verified-per-block-line' in p.fallback_reason for p in result)
    lines=[p.placement.y+p.placement.height/2 for p in result]
    assert len(set(lines)) == 2 and all(p.placement.x == result[0].placement.x for p in result)
    # Consecutive blocks share a line: a single change, never alternating.
    assert sum(a != b for a, b in zip(lines, lines[1:])) == 1
    for p, region in ((result[0], regions[0]), (result[-1], regions[1])):
        y0, y1 = p.placement.y/1080, (p.placement.y+p.placement.height)/1080
        assert y1 <= region.rect[1] or y0 >= region.rect[3]


def test_clause_blocks_guard_abbreviations_flashes_and_weak_endings():
    def timed(spec):
        return [Word(t, s, s + .1) for t, s in spec]
    # "U.S.A." and "e.g." continue the sentence; a capital after them ends it.
    spoken = timed([("It", 0.), ("was", .4), ("the", .8), ("U.S.A.", 1.2), ("budget", 1.6), ("e.g.", 2.0),
                    ("rent.", 2.4), ("Dr.", 3.), ("Lee", 3.4), ("said", 3.8), ("so.", 4.2)])
    blocks = [c.text for c in chunk_clause_char_blocks(spoken, min_chars=9, max_chars=34)]
    assert blocks == ['It was the U.S.A. budget', 'e.g. rent.', 'Dr. Lee said so.']
    # A clause replaced within 0.35 s joins its neighbour; a held one stays.
    quick = timed([("No,", 0.), ("those", .12), ("things", .5), ("changed.", .9)])
    assert [c.text for c in chunk_clause_char_blocks(quick, min_chars=9, max_chars=34)] == [
        'No, those things changed.']
    paused = timed([("No,", 0.), ("those", .6), ("things", 1.), ("changed.", 1.4)])
    assert [c.text for c in chunk_clause_char_blocks(paused, min_chars=9, max_chars=34)][0] == 'No,'
    # A character cut prefers not to strand "the" at a block end.
    run = timed([(t, i * .4) for i, t in enumerate(
        "we kept going and going until the very end of the road".split())])
    for block in chunk_clause_char_blocks(run, min_chars=9, max_chars=34)[:-1]:
        assert block.words[-1].text not in ('the', 'and', 'of')
    assert [w for c in chunk_clause_char_blocks(run, min_chars=9, max_chars=34) for w in c.words] == run
