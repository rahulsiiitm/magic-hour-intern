"""Pastor identity, stressed headline grammar, motion and sealed replay."""
from unittest.mock import patch

import pytest

from magic_hour_subtitles.core.models import Caption, Word, StyleConfig, LayoutConfig, VideoInfo, SemanticFontRole
from magic_hour_subtitles._2_speech.prominence import WordProminence
from magic_hour_subtitles._3_creative.motion.keyframe_motion import (motion_extent, onset_readability_errors,
                                                    resolve_motion_preset, validate_keyframe_motion_plan)
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import (compile_creative_plan, creative_plan_to_layout_input,
                                                             finalize_creative_plan)
from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import (HEADLINE_SCALE, SUPPORT_SCALE,
                                                                headline_indices)
from magic_hour_subtitles._3_creative.style.template_adaptation import adapt_template_plans, apply_template_execution_settings
from magic_hour_subtitles._3_creative.style.template_registry import (EXPERIMENTAL_TEMPLATE_IDS, LAUNCH_TEMPLATE_IDS,
                                                     TEMPLATE_CATALOG, resolve_production_template)
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config

YELLOW, SOFT = '#F2E14C', '#FBF4D2'


def fixture(video=VideoInfo(1080, 1920, 30, 20.)):
    template = resolve_production_template(explicit_template='pastor').template
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    return template, video, style, layout


def plans_for(*phrases):
    return analyze_captions([Caption([Word(t, i * 3 + j * .3, i * 3 + (j + 1) * .3)
                                      for j, t in enumerate(text.split())])
                             for i, text in enumerate(phrases)])


def test_support_keeps_I_and_spoken_runs_around_the_headline():
    from magic_hour_subtitles._3_creative.typography.display_text import lowercase_display_text
    assert [lowercase_display_text(t) for t in ('I', 'I,', "I'm", 'I’ve', 'BREAK', 'AI')] == [
        'I','I,',"I'm",'I’ve','break','ai']
    template, video, style, layout = fixture()
    plans = plans_for('I break bad habits today')
    plan = adapt_template_plans(plans,template,stress(plans,(3,)),style=style,layout=layout,
                               video_info=video)[0]
    support = [row.indices for row in plan.resolved_lines if row.indices != plan.primary_span]
    assert support == [(0,1),(4,)]
    tokens = LayoutEngine(video,style,layout)._resolved_plan_engine(plan)._dynamic_display_tokens(plan)
    assert tokens[0].text == 'I'
    assert [w for p in plans for w in p.caption.words] == plan.caption.words


def test_reading_line_shot_lock_keeps_top_edge_through_size_and_clear_face_changes():
    import numpy as np
    from dataclasses import replace
    from magic_hour_subtitles.core.models import FaceDirectionEvidence, FrameAnalysis
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.presets import resolve_platform_safe_area
    video = VideoInfo(960,540,30,4.)
    plans = analyze_captions([Caption([Word('steady',float(i),i+.8)]) for i in range(4)])
    empty = np.zeros((90,160),dtype=np.uint8)
    frames = [FrameAnalysis(i*.2,i,160,90,empty,empty,empty,scene_cut=i==15,
                           face_directions=(FaceDirectionEvidence((.3,.12,.7,.4),'frontal',.95),)
                           if i<8 else ()) for i in range(20)]
    planner = PlacementPlanner(video,LayoutConfig(),production=True)
    area = resolve_platform_safe_area(None,960,540)
    sizes = [(400,100),(500,160),(200,50),(400,100)]
    placed = planner.plan_reading_line(plans,frames,sizes,safe_area=area,anchor=('top',.1),
                                      face_overlap=.01,lock_shot=True)
    assert len({p.placement.y for p in placed[:3]}) == 1
    assert placed[3].placement.y < placed[2].placement.y
    assert [p.placement.height for p in placed] == [s[1] for s in sizes]


def test_close_up_face_filling_the_band_keeps_the_block_off_the_forehead():
    import numpy as np
    from magic_hour_subtitles.core.models import FaceDirectionEvidence, FrameAnalysis
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.presets import resolve_platform_safe_area
    video = VideoInfo(960,540,30,2.)
    plans = analyze_captions([Caption([Word('hear',0.,1.5)])])
    empty = np.zeros((90,160),dtype=np.uint8)
    # A close-up: the face box spans the whole safe band, so every position
    # touches it in every frame; only its lower edge leaves the face mostly clear.
    frames = [FrameAnalysis(i*.2,i,160,90,empty,empty,empty,
                            face_directions=(FaceDirectionEvidence((.3,.05,.75,.8),'frontal',.95),))
              for i in range(10)]
    planner = PlacementPlanner(video,LayoutConfig(),production=True)
    placed = planner.plan_reading_line(plans,frames,[(300,90)],safe_area=resolve_platform_safe_area(None,960,540),
                                      anchor=('top',.07),face_overlap=.01,lock_shot=True)[0]
    assert placed.degraded and placed.change_reason.endswith('-least-bad')
    # The least-covered spot is at the bottom of the band, not the top line.
    assert placed.placement.y + placed.placement.height > .8 * 540


def test_final_face_side_mode_cannot_release_a_clear_held_shot_anchor():
    from dataclasses import replace
    from magic_hour_subtitles.core.models import Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video=VideoInfo(960,540,30,10.)
    plans=plans_for('one steady line','another steady line','last steady line')
    proposed=[PlacementPlan(p,Placement('lower-center',300,80 if i else 310,300,70),
                            display_start=p.caption.start,display_end=p.caption.end)
              for i,p in enumerate(plans)]
    held=PlacementPlanner(video,LayoutConfig(),production=True).hold_shot_placements(plans,[],proposed)
    assert {p.placement.y for p in held} == {310}
    assert held[1].change_reason == 'shot-held'


def test_below_face_shot_holds_bottom_edge_when_support_rows_grow():
    from magic_hour_subtitles.core.models import Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video=VideoInfo(960,540,30,10.)
    plans=plans_for('one steady line','another steady line')
    proposed=[PlacementPlan(p,Placement('offset-center',300,310 if i == 0 else 80,300,70 if i == 0 else 140),
                            display_start=p.caption.start,display_end=p.caption.end)
              for i,p in enumerate(plans)]
    held=PlacementPlanner(video,LayoutConfig(),production=True).hold_shot_placements(plans,[],proposed)
    assert [p.placement.y+p.placement.height for p in held] == [380,380]
    assert held[1].change_reason == 'shot-held'


def test_shot_lock_does_not_jump_between_two_face_conflicting_fallbacks():
    from magic_hour_subtitles.core.models import Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video=VideoInfo(960,540,30,10.)
    plans=plans_for('one steady line','another steady line')
    proposed=[PlacementPlan(p,Placement('offset-center',300,310 if i == 0 else 80,300,70),
                            display_start=p.caption.start,display_end=p.caption.end,degraded=True)
              for i,p in enumerate(plans)]
    planner=PlacementPlanner(video,LayoutConfig(),production=True)
    with patch.object(planner,'_face_side_violation',return_value='face-overlap'):
        held=planner.hold_shot_placements(plans,[],proposed)
    assert [p.placement.y for p in held] == [310,310]
    assert held[1].degraded and held[1].change_reason == 'shot-held-degraded:face-overlap'


def stress(plans, winners):
    """Measured acoustic evidence selecting ``winners[i]`` in block ``i``."""
    return tuple(tuple(WordProminence(k, w.text, .8, .8, 0., 0., SemanticFontRole.BASE,
                                      selected=k == winners[i], acoustic_confidence=1.,
                                      reasons=('stress:measured',))
                       for k, w in enumerate(p.caption.words)) for i, p in enumerate(plans))


def test_identity_fonts_palette_and_redline_speech_grammar():
    template, _, style, layout = fixture()
    redline = TEMPLATE_CATALOG['redline_kinetic']
    assert 'pastor' in EXPERIMENTAL_TEMPLATE_IDS and 'pastor' not in LAUNCH_TEMPLATE_IDS
    assert FONT_REGISTRY[template.preset.hero_font].family == 'Anton'
    assert FONT_REGISTRY[template.preset.primary_font].family == 'Montserrat'
    assert style.highlight_color == YELLOW and style.font_color == SOFT and not style.uppercase
    # Clean type: a slight soft shadow, no outline, glow or backing by default.
    assert style.shadow_alpha > 0 and style.outline_width == 0 and not style.backplate_enabled
    assert style.perceptual_word_offset_ms == 0 and layout.max_lines == 3
    # Redline's segmentation and stress settings; its own look and placement.
    for field in ('weak_boundary_words', 'release_hanging_words', 'max_block_words',
                  'emphasis_threshold', 'hero_threshold', 'hero_fraction', 'hero_gap_seconds'):
        assert getattr(template, field) == getattr(redline, field)
    assert template.stressed_headline_grammar and not template.kinetic_grammar
    assert template.reading_line_placement and template.reading_line_anchor[0] == 'top'
    assert template.reading_line_anchor[1] < .2
    # Any real overlap with a face in the top band moves the block (planner default: 20%).
    from magic_hour_subtitles._3_creative.placement.placement import READING_LINE_FACE_OVERLAP
    assert template.reading_line_face_overlap < READING_LINE_FACE_OVERLAP
    assert template.keyframe_motion == 'pastor_pop' and template.frame_exact_export


def test_stressed_word_becomes_huge_upper_case_headline_above_quiet_support():
    template, video, style, layout = fixture()
    plans = plans_for('you have to break habits', 'this is the power of ambition')
    adapted = adapt_template_plans(plans, template, stress(plans, (3, 5)), style=style, layout=layout,
                                   video_info=video)
    assert [w for p in adapted for w in p.caption.words] == [w for p in plans for w in p.caption.words]
    first = adapted[0]
    # "break" was stressed; the adjacent content word "habits" joins it.
    assert first.primary_span == (3, 4) and first.design_intensity == 'ACCENT'
    assert [row.indices for row in first.resolved_lines] == [(3, 4), (0, 1, 2)]
    assert first.resolved_lines[0].gap_after_em > 0
    # Two headline words stay apart through the 1.08x pop overshoot.
    states = LayoutEngine(video, style, layout, composition_policy=template.composition).build_dynamic_states([first])
    big = [w for w in states[-1].rendered_words if w.text in ('BREAK', 'HABITS')]
    from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_word_bounds
    left, right = (measure_rendered_word_bounds(style, w) for w in sorted(big, key=lambda w: w.x))
    grow = (motion_extent(resolve_motion_preset('pastor_pop')).max_scale - 1) / 2 * max(
        left[2] - left[0], right[2] - right[0])
    assert right[0] - left[2] > 2 * grow
    for k, role in enumerate(first.resolved_word_styles):
        big = k in first.primary_span
        assert role.uppercase == big and role.lowercase == (not big)
        assert role.color == (YELLOW if big else SOFT)
        # The headline is fitted to the frame; support keeps its authored size.
        assert role.scale >= 2 * SUPPORT_SCALE if big else role.scale == SUPPORT_SCALE
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    texts = [w.text for w in engine.build_dynamic_states([first])[-1].rendered_words if w.text]
    assert texts == ['BREAK', 'HABITS', 'you', 'have', 'to']  # headline row first
    # Idempotent: replanning sealed plans changes nothing.
    assert adapted == adapt_template_plans(adapted, template, style=style, layout=layout, video_info=video)


def test_headline_companions_and_unaccented_blocks():
    from dataclasses import replace
    power, little, go, habit = plans_for('the power of ambition', 'it is so', 'go', 'you have the habit')
    # "power" and "ambition" are not adjacent; a stopword never joins the headline.
    assert headline_indices(replace(power, primary_span=(1,), v3_hero_index=1)) == (1,)
    # A block without content words has no headline, even when a word was stressed.
    assert headline_indices(replace(little, primary_span=(1,), v3_hero_index=1)) == ()
    assert headline_indices(replace(go, primary_span=(), v3_hero_index=None)) == ()
    # A stressed function word ("have") hands the headline to the strongest content word.
    assert headline_indices(replace(habit, primary_span=(1,), v3_hero_index=1)) == (3,)
    # Without a stress winner the strongest measured content word leads.
    unstressed = replace(power, primary_span=(), v3_hero_index=None)
    words = unstressed.caption.words
    scores = {(w.text, w.start, w.end): .9 if w.text == 'power' else .2 for w in words}
    assert headline_indices(unstressed, scores) == (1,)
    assert headline_indices(unstressed) == (3,)  # unmeasured: the longest content word
    # Weak headline words lead only blocks without a content word, and may join one.
    anyone, car = plans_for("don't tell anyone", 'my first car')
    assert headline_indices(replace(anyone, primary_span=(0,), v3_hero_index=0)) == (2,)
    assert headline_indices(replace(car, primary_span=(), v3_hero_index=None)) == (1, 2)


def test_every_block_gets_a_headline_and_filler_joins_a_neighbour():
    template, video, style, layout = fixture()
    plans = plans_for('that we,', 'build better habits', 'every morning')
    # Filler sits right before the next phrase.
    words = [Word(w.text, 2.4 + j * .3, 2.4 + (j + 1) * .3) for j, w in enumerate(plans[0].caption.words)]
    plans = analyze_captions([Caption(words), plans[1].caption, plans[2].caption])
    adapted = adapt_template_plans(plans, template, stress(plans, (0, 0, 0)), style=style, layout=layout,
                                   video_info=video)
    assert [w for p in adapted for w in p.caption.words] == [w for p in plans for w in p.caption.words]
    assert [[w.text for w in p.caption.words] for p in adapted] == [
        ['that', 'we,', 'build', 'better', 'habits'], ['every', 'morning']]
    for plan in adapted:
        assert plan.primary_span and plan.design_intensity in ('ACCENT', 'HERO')
        assert all(plan.resolved_word_styles[k].uppercase for k in plan.primary_span)
    # The stressed function word "that" is not the headline; "build better" is.
    assert [adapted[0].caption.words[k].text for k in adapted[0].primary_span] == ['build', 'better']
    assert adapted[0].resolved_lines[0].indices == adapted[0].primary_span


def test_headline_spans_the_safe_width_and_caps_its_height():
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import (HEADLINE_MAX_HEIGHT, _headline_only)
    for video in (VideoInfo(720, 1280, 30, 10.), VideoInfo(1920, 1080, 30, 10.)):
        template, video, style, layout = fixture(video)
        engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
        long_word, short_word = adapt_template_plans(
            plans := plans_for('this is transformation', 'duo.'), template, stress(plans, (2, 0)),
            style=style, layout=layout, video_info=video)
        width, height = engine.measure_dynamic_caption(_headline_only(long_word))
        share = .85 if video.height > video.width else .40
        assert .9 * min(share * video.width, engine.area_width) <= width <= engine.area_width
        assert height <= HEADLINE_MAX_HEIGHT * video.height + 2
        # A short word is height-capped rather than stretched to the width.
        _, short_height = engine.measure_dynamic_caption(_headline_only(short_word))
        assert short_height >= .95 * HEADLINE_MAX_HEIGHT * video.height


def test_landing_accent_splits_into_its_own_headline_block():
    template, video, style, layout = fixture()
    plans = plans_for('this is the power of ambition')
    adapted = adapt_template_plans(plans, template, stress(plans, (5,)), style=style, layout=layout,
                                   video_info=video)
    # Redline's punch split: the lead-in stays quiet, the landing word is alone.
    assert [[w.text for w in p.caption.words] for p in adapted] == [
        ['this', 'is', 'the', 'power', 'of'], ['ambition']]
    # The lead-in still carries its own headline: its strongest content word.
    assert adapted[0].design_intensity == 'ACCENT' and adapted[0].primary_span == (3,)
    assert adapted[1].primary_span == (0,) and adapted[1].resolved_word_styles[0].uppercase


def test_wide_support_wraps_and_blocks_fit_the_canvas():
    template, video, style, layout = fixture()
    plans = plans_for('whatever you do every single morning matters', 'Transformation')
    adapted = adapt_template_plans(plans, template, stress(plans, (6, 0)), style=style, layout=layout,
                                   video_info=video)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    for plan in adapted:
        width, _ = engine.measure_dynamic_caption(plan)
        assert width <= engine.area_width
        covered = sorted(k for row in plan.resolved_lines for k in row.indices)
        assert covered == list(range(len(plan.caption.words)))
    # The landing word split off; the lead-in's support wraps beneath its own headline.
    assert [len(p.resolved_lines) for p in adapted] == [3, 1, 1]
    assert adapted[0].design_intensity == 'ACCENT' and adapted[2].primary_span == (0,)


def test_pastor_pop_motion_rises_with_overshoot_and_stays_readable():
    plan = resolve_motion_preset('pastor_pop')
    assert not validate_keyframe_motion_plan(plan) and not onset_readability_errors(plan)
    extent = motion_extent(plan)
    assert extent.max_scale > 1.03  # overshoot
    assert extent.dy_em[1] >= .35 and extent.dy_em[0] < 0  # from below, slight upward overshoot
    assert {t.targets for t in plan.tracks} == {'primary', 'non_primary'}
    # The headline pops at full opacity: its yellow is never dimmed.
    assert all(value == 1. for t in plan.tracks if t.targets == 'primary'
               for kf in t.keyframes for name, value in kf.values if name == 'opacity')


def test_sealed_plan_replays_without_regrammar(tmp_path):
    template, video, style, layout = fixture(VideoInfo(1920, 1080, 30, 10.))
    plans = plans_for('you have to break habits', 'and then what')
    adapted = adapt_template_plans(plans, template, stress(plans, (3, 2)), style=style, layout=layout,
                                   video_info=video)
    draft = compile_creative_plan(adapted, video, style=style, layout=layout, template=template)
    projected, _, style = creative_plan_to_layout_input(draft, adapted, style)
    states = LayoutEngine(video, style, layout, composition_policy=template.composition).build_dynamic_states(projected)
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'identity')
    final = finalize_creative_plan(draft, states=states, plans=projected, style=style, layout=layout,
                                   video_info=video, source_video=source)
    path = tmp_path / 'plan.json'
    save_creative_plan(final, path)
    loaded = load_creative_plan(path)
    assert loaded.template_id == 'pastor' and loaded.template_revision == 3
    assert any(role.lowercase for c in loaded.captions for role in c.resolved_word_styles)
    with patch('magic_hour_subtitles._3_creative.style.template_registry.TEMPLATE_CATALOG', {}), patch(
            'magic_hour_subtitles._3_creative.style.template_adaptation.adapt_template_plans',
            side_effect=AssertionError('adaptation during replay')):
        assert build_states_from_creative_plan(loaded, video) == list(final.approved_states)


def test_landscape_face_side_only_for_blocks_a_face_pushes_off_the_top_line():
    from types import SimpleNamespace
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import _face_pushed, _legible
    assert TEMPLATE_CATALOG['pastor'].landscape_face_side
    line = [SimpleNamespace(change_reason=r) for r in (
        'initial-reading-line', 'face-occlusion-shift', 'stable-offset-line',
        'return-to-reading-line', 'occupancy-cost-shift', 'stable-offset-line', 'face-occlusion-least-bad')]
    # An occupancy shift (burned-in card) is not a reason to move beside the face.
    assert _face_pushed(line) == [False, True, True, False, False, False, True]
    # A close-up: no clear position anywhere on the line while a face is present.
    stuck = SimpleNamespace(change_reason='occupancy-cost-least-bad', degraded=True, person_present=True)
    empty = SimpleNamespace(change_reason='occupancy-cost-least-bad', degraded=True, person_present=False)
    assert _face_pushed([stuck, empty]) == [True, False]
    template, video, style, layout = fixture(VideoInfo(1920, 1080, 30, 10.))
    plans = plans_for('you have to break habits')
    plan = adapt_template_plans(plans, template, stress(plans, (3,)), style=style, layout=layout,
                                video_info=video)[0]
    from dataclasses import replace
    assert _legible(plan, plan)
    tiny = replace(plan, resolved_word_styles=tuple(replace(w, scale=w.scale * .5)
                                                    for w in plan.resolved_word_styles))
    assert not _legible(tiny, plan)  # support below 90% of its authored size
    # Close-ups shrink the whole block together, keeping the hierarchy.
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import CLOSE_UP_MIN_SCALE, _fit_close_up_block
    narrow = _fit_close_up_block(plan, video, style, layout, template.composition, max_width=round(.18 * 1920))
    ratios = {round(n.scale / a.scale, 3) for n, a in zip(narrow.resolved_word_styles, plan.resolved_word_styles)}
    assert len(ratios) == 1
    ratio = next(iter(ratios))
    assert ratio < 1
    assert _legible(narrow, plan, CLOSE_UP_MIN_SCALE) == (ratio >= CLOSE_UP_MIN_SCALE)
    # A long height-capped headline under 2x its support keeps its own ratio.
    head = set(plan.primary_span)
    close = replace(plan, resolved_word_styles=tuple(replace(w, scale=1.8) if k in head else replace(w, scale=1.)
                                                     for k, w in enumerate(plan.resolved_word_styles)))
    assert _legible(close, close)
    squeezed = replace(close, resolved_word_styles=tuple(replace(w, scale=1.5) if k in head else w
                                                         for k, w in enumerate(close.resolved_word_styles)))
    assert not _legible(squeezed, close)


def test_headline_words_pop_at_full_opacity_when_spoken_after_support():
    from fractions import Fraction
    from magic_hour_subtitles._4_layout.keyframe_sampling import animate_caption_states
    template, video, style, layout = fixture()
    plans = plans_for('you have to break habits')
    plan = adapt_template_plans(plans, template, stress(plans, (3,)), style=style, layout=layout,
                                video_info=video)[0]
    layout_states = LayoutEngine(video, style, layout,
                                 composition_policy=template.composition).build_dynamic_states([plan])
    # The headline row renders first although "you have to" is spoken first.
    assert [w.text for w in layout_states[-1].rendered_words][:2] == ['BREAK', 'HABITS']
    assert template.primary_at_block_start
    states, _ = animate_caption_states(layout_states, [plan], 'pastor_pop', rate=Fraction(30),
                                       video_duration=video.duration, font_size=style.font_size,
                                       primary_at_block_start=True)
    words = [w for s in states for w in s.rendered_words if w.text]
    # The headline is on screen from the block's first frame, before "break" is
    # spoken; support keeps its spoken onsets.
    first = {w.text for w in states[0].rendered_words if w.text}
    assert {'BREAK', 'HABITS', 'you'} <= first and 'have' not in first
    onset = lambda text: min(s.start for s in states for w in s.rendered_words if w.text == text)  # noqa: E731
    assert onset('to') >= plan.caption.words[2].start - 1 / 30
    spoken, _ = animate_caption_states(layout_states, [plan], 'pastor_pop', rate=Fraction(30),
                                       video_duration=video.duration, font_size=style.font_size)
    assert 'BREAK' not in {w.text for w in spoken[0].rendered_words}  # opt-in only
    for text in ('BREAK', 'HABITS'):
        drawn = [w for w in words if w.text == text]
        assert min(w.opacity for w in drawn) == 1.  # never dimmed
        assert len({round(w.scale, 3) for w in drawn}) > 1  # pops
    assert min(w.opacity for w in words if w.text == 'you') < 1.  # support fades in


def test_landscape_support_is_larger_than_the_resolved_body_size():
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import LANDSCAPE_SUPPORT_GROWTH
    template = resolve_production_template(explicit_template='pastor').template
    sizes = {}
    for video in (VideoInfo(1280, 720, 24, 10.), VideoInfo(720, 1280, 24, 10.)):
        style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
        style = apply_caption_style_preset(style, template.preset)
        base = style.font_size
        style, _ = apply_template_execution_settings(style, layout, template, video)
        sizes[video.width > video.height] = (base, style.font_size)
    assert sizes[True][1] == round(sizes[True][0] * LANDSCAPE_SUPPORT_GROWTH)
    assert sizes[False][1] == sizes[False][0]  # portrait unchanged
