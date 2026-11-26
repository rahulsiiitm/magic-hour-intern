"""Ezra (tscaps templates/ezra) identity, isolated-word grammar, motion and placement."""
from fractions import Fraction

import pytest

from magic_hour_subtitles.core.models import LayoutConfig, Placement, RenderedWord, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks
from magic_hour_subtitles._3_creative.motion.keyframe_motion import (onset_readability_errors, resolve_motion_preset,
                                                    validate_keyframe_motion_plan)
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.isolated_word_treatments import isolated_word_index
from magic_hour_subtitles._3_creative.style.template_adaptation import adapt_template_plans, apply_template_execution_settings
from magic_hour_subtitles._3_creative.style.template_registry import (FINAL_TEMPLATE_IDS,
                                                     resolve_production_template)
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.keyframe_sampling import AnimatedCaption, _frame_words
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode

TEXT = "I'd say sort of more than a memory. It is just a feeling that we share"


def words(text=TEXT, step=.3):
    return [Word(t, .2 + i * step, .2 + i * step + .25) for i, t in enumerate(text.split())]


def fixture(video, text=TEXT):
    template = resolve_production_template(explicit_template='ezra').template
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    captions = chunk_clause_char_blocks(words(text), min_chars=6, max_chars=35, sentence_only=True)
    plans = adapt_template_plans(analyze_captions(captions), template, style=style, layout=layout,
                                 video_info=video)
    return template, style, layout, plans


def test_identity_fonts_and_reference_values():
    template, style, layout, _ = fixture(VideoInfo(720, 1280, 30, 8.))
    assert 'ezra' in FINAL_TEMPLATE_IDS
    small, big = FONT_REGISTRY[template.preset.primary_font], FONT_REGISTRY[template.preset.hero_font]
    assert small.path.name == 'Fraunces_72pt-Bold.ttf' and big.path.name == 'Fraunces_72pt-Black.ttf'
    # 3.6cqh; 0 .03em .25em black shadow over a 0 0 .5em black haze at 21.25%.
    assert style.font_size == round(1280 * .056)
    assert style.shadow_alpha == 255 and style.black_glow_enabled and style.black_glow_alpha == 190
    assert not style.shadow_under_glow and not style.white_glow_enabled
    assert style.outline_width == 0 and not style.backplate_enabled
    assert template.clause_char_limits == (6, 35) and template.sentence_boundaries_only
    assert template.reading_line_anchor == ('top', .55) and template.reading_line_left == .06
    assert template.keyframe_motion == 'ezra_entrance' and template.frame_exact_export
    # Only the platform's left inset bounds a left-aligned block.
    assert layout.margin_x == 36


def test_sentence_boundaries_ignore_clause_punctuation():
    captions = chunk_clause_char_blocks(words("Well, yes. I think so, really"), min_chars=6, max_chars=35,
                                        sentence_only=True)
    assert [' '.join(w.text for w in c.words) for c in captions] == ['Well, yes.', 'I think so, really']


def test_isolated_word_follows_time_on_screen():
    texts, starts = ['sort', 'of', 'more', 'than', 'a', 'memory'], [0., .2, .4, .6, .8, 1.]
    assert isolated_word_index(texts, starts, 1.85) == 5          # last word on screen .85 s
    assert isolated_word_index(texts, starts, 1.7) == 3           # 'memory' .7 s: 'than' 1.1 s wins
    # No word reaches .8 s: the looser .6 s pass picks the latest that does.
    assert isolated_word_index(['so', 'of', 'more', 'than', 'a', 'memory'], [0, .2, 1.6, 1.65, 1.7, 1.75], 2.35) == 5
    assert isolated_word_index(['memory', 'a'], [0., .1], 5.) is None  # first word never qualifies


def test_rows_left_aligned_with_big_word_second():
    for video in (VideoInfo(720, 1280, 30, 8.), VideoInfo(1920, 1080, 30, 8.)):
        _template, style, layout, plans = fixture(video)
        # "memory." leaves too soon and the other 4+ letter words are filler
        # ("sort", "more", "than"): the block stays one plain line.
        assert [w.text for w in plans[0].caption.words] == "I'd say sort of more than a memory.".split()
        assert not plans[0].primary_span and all(r.scale == 1. for r in plans[0].resolved_word_styles)
        first = plans[1]
        rows = first.resolved_lines
        big = first.primary_span
        assert len(big) == 1 and (big[0],) in [r.indices for r in rows]
        assert all(r.alignment == 'left' and r.line_box_em for r in rows)
        roles = first.resolved_word_styles
        assert 1.2 <= roles[big[0]].scale <= 2.1 and all(r.scale == 1. for i, r in enumerate(roles) if i != big[0])
        engine = LayoutEngine(video, style, layout)
        planned = engine._resolved_plan_engine(first)
        width, height = planned.measure_dynamic_caption(first)
        placement = Placement('lower-center', 40, 300, width, height)
        snapshot = dict(planned._position_dynamic_caption(first, placement))
        def left(i):  # RenderedWord.x is the slot centre.
            return snapshot[i].x - planned._dynamic_slot_width(snapshot[i].text, first, i) / 2
        start, isolated = rows[0].indices[0], big[0]
        assert snapshot[isolated].y > snapshot[start].y
        # Rows share the segment's left edge; each word's .08em margin is its indent.
        margins = .08 * (roles[isolated].scale - 1) * style.font_size
        assert abs(left(isolated) - left(start) - margins) <= 2


def test_entrance_fades_without_travel_or_scale():
    plan = resolve_motion_preset('ezra_entrance')
    assert validate_keyframe_motion_plan(plan) == [] and onset_readability_errors(plan) == []
    rest = RenderedWord('word', 100, 50, is_current=True)
    caption = AnimatedCaption(words=(rest, rest), reveal_times=(0., 0.), line_of_word=(0, 1), start=0., end=2.,
                              font_size=40, primary_span=(1,), frame_width=720)
    rate = Fraction(30)
    onset = dict(_frame_words(plan, caption, 0, rate))
    assert onset[1].x == 100 and round(onset[1].opacity, 2) == .65
    assert onset[0].x == 100 and onset[0].scale == 1.
    settled = dict(_frame_words(plan, caption, 7, rate))
    assert settled[1].x == 100 and settled[0].scale == 1. and settled[0].opacity == 1.


def test_landscape_revision_two_size_and_face_side_fallback():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.isolated_word_treatments import plan_isolated_word_face_side
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    video = VideoInfo(1920, 1080, 30, 8.)
    template, style, layout, plans = fixture(video)
    assert template.landscape_face_side and style.font_size == round(1080 * .075)
    assert fixture(VideoInfo(720, 1280, 30, 8.))[1].font_size == round(1280 * .056)
    engine = LayoutEngine(video, style, layout)
    measure = lambda p: engine._resolved_plan_engine(p).measure_dynamic_caption(p)
    area = resolve_platform_safe_area(None, 1920, 1080)
    reading = PlacementPlanner(video, layout, production=True).plan_reading_line(
        plans, [], [measure(p) for p in plans], safe_area=area, anchor=template.reading_line_anchor,
        left=template.reading_line_left)
    out_plans, placements = plan_isolated_word_face_side(
        plans, template, style=style, layout=layout, video_info=video, analyses=[], occupancy_track=None,
        safe_area=area, reading_line=reading, measure=measure)
    # No face evidence: every block keeps the revision 1 bottom-left reading line.
    assert [p.placement for p in placements] == [p.placement for p in reading]
    assert all(p.prominence_reasons[-1] == 'ezra:reading-line:no-reliable-face' for p in out_plans)


def test_fade_has_no_frame_travel_on_either_side_of_face():
    from dataclasses import replace
    plan = resolve_motion_preset('ezra_entrance')
    rest = RenderedWord('word', 900, 50, is_current=True)
    caption = AnimatedCaption(words=(rest,), reveal_times=(0.,), line_of_word=(0,), start=0., end=2.,
                              font_size=40, primary_span=(0,), frame_width=1920)
    assert dict(_frame_words(plan, caption, 0, Fraction(30)))[0].x == 900
    mirrored = replace(caption, mirror_frame_travel=True)
    assert dict(_frame_words(plan, mirrored, 0, Fraction(30)))[0].x == 900


def test_isolated_word_is_never_filler():
    assert isolated_word_index(['so', 'of', 'more', 'than', 'a', 'memory'], [0, .2, .4, .6, .8, 1.], 3.,
                               eligible={5}) == 5
    assert isolated_word_index(['I', 'think', 'that', 'than'], [0, .2, .4, .6], 3., eligible={1}) == 1
    assert isolated_word_index(['and', 'that', 'was'], [0, .2, .4], 3., eligible=set()) is None


def test_big_line_keeps_its_descenders_clear_of_the_next_line():
    # Founder 2026-10-31: "thought," collided with "some part". The big line is
    # trimmed to cap height above its baseline but keeps its own ink below it.
    video = VideoInfo(1920, 1080, 30, 8.)
    _template, style, layout, plans = fixture(video, "We fought for every single thing we had")
    block = plans[0]
    (big,) = block.primary_span
    assert block.caption.words[big].text == 'fought'
    rows = block.resolved_lines
    k = next(k for k, r in enumerate(rows) if r.indices == (big,))
    assert k + 1 < len(rows) and rows[k].line_box_em[1] > .2   # the g's tail
    planned = LayoutEngine(video, style, layout)._resolved_plan_engine(block)
    width, height = planned.measure_dynamic_caption(block)
    snapshot = dict(planned._position_dynamic_caption(block, Placement('lower-center', 40, 300, width, height)))
    big_px = block.resolved_word_styles[big].scale * style.font_size
    below = rows[k + 1].indices[0]
    # Baseline-to-baseline distance covers the tail, the .1em gap and the next row's ascent.
    assert snapshot[below].y - snapshot[big].y >= (rows[k].line_box_em[1] + .1) * big_px


def test_one_readability_look_without_adaptive_backing():
    from magic_hour_subtitles._3_creative.style.caption_style_presets import caption_style_preset_named
    from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG
    # The haze, shadow and bright-backdrop shadow are Ezra's device: no grey box
    # or per-word edge switches on for some captions and not others.
    assert caption_style_preset_named('ezra').authored_readability
    assert TEMPLATE_CATALOG['ezra'].bright_backdrop_shadow


def _held_line(sizes, frames=(), video=VideoInfo(1920, 1080, 30, 4.)):
    from magic_hour_subtitles.core.models import Caption
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    plans = analyze_captions([Caption([Word('steady', float(i), i + .8)]) for i in range(len(sizes))])
    return PlacementPlanner(video, LayoutConfig(), production=True).plan_reading_line(
        plans, list(frames), sizes, safe_area=resolve_platform_safe_area(None, video.width, video.height),
        anchor=('top', .55), left=.06, lock_shot=True, bottom_inset=.10, compare_face_cover=True)


def test_held_line_starts_every_block_at_one_point():
    # Founder 2026-10-31: no layout shift. A block too tall for the .55 line
    # raises the whole line once, so short and tall blocks share one start.
    placed = _held_line([(800, 150), (800, 420), (800, 280)])
    tops = {p.placement.y for p in placed}
    assert len(tops) == 1 and placed[1].placement.y + 420 <= .9 * 1080
    assert .5 * 1080 < tops.pop() < .55 * 1080
    # A far taller block does not move the line; it rises alone and the rest
    # of its shot holds its start.
    placed = _held_line([(800, 150), (800, 640), (800, 280)])
    assert placed[0].placement.y == round(.55 * 1080)
    assert placed[1].placement.y == placed[2].placement.y == round(.9 * 1080) - 640


def test_nearby_start_is_kept_across_a_cut():
    import numpy as np
    from magic_hour_subtitles.core.models import FaceDirectionEvidence, FrameAnalysis
    empty = np.zeros((90, 160), dtype=np.uint8)
    # A face under the line's first rows during the first block moves it down a
    # little; after the cut the line is clear, but the next block starts at the
    # same point instead of jumping back up.
    face = (FaceDirectionEvidence((.05, .55, .3, .57), 'frontal', .95),)
    frames = [FrameAnalysis(i * .2, i, 160, 90, empty, empty, empty, scene_cut=i == 5,
                            face_directions=face if i < 5 else ()) for i in range(10)]
    first, second = _held_line([(800, 150), (800, 150)], frames)
    assert first.placement.y > round(.55 * 1080) and first.change_reason == 'face-occlusion-shift'
    assert second.placement.y == first.placement.y and second.change_reason == 'same-start-held'


def test_a_held_start_is_kept_only_when_it_covers_no_more_face():
    import numpy as np
    from magic_hour_subtitles.core.models import FaceDirectionEvidence, FrameAnalysis
    empty = np.zeros((90, 160), dtype=np.uint8)

    def frames(box_then):
        low = FaceDirectionEvidence((.05, .3, .5, .95), 'frontal', .95)   # moves block 1 to the top
        return [FrameAnalysis(i * .2, i, 160, 90, empty, empty, empty,
                              face_directions=(low if i < 5 else FaceDirectionEvidence(box_then, 'frontal', .95),))
                for i in range(15)]

    # Every position then touches the tall face, but the top covers far more of it.
    first, second = _held_line([(800, 150), (800, 420)], frames((.05, 0., .5, .72)))
    assert first.placement.y < .3 * 1080
    assert second.degraded and second.placement.y + second.placement.height == round(.9 * 1080)
    # A face that every position covers equally: the block keeps the held start.
    first, second = _held_line([(800, 150), (800, 420)], frames((.05, 0., .5, 1.)))
    assert second.degraded and second.placement.y == first.placement.y
    assert second.change_reason.endswith(':held')


@pytest.mark.parametrize('face_left, cut, held', [
    (465, 2.0, True),    # only the clearance margin, for the last .2 s: stay
    (440, 2.0, False),   # the next shot's face itself is under the text
    (465, 1.4, False),   # .8 s in the next shot is long enough to move for
])
def test_a_brief_tail_past_a_cut_does_not_move_a_held_caption(face_left, cut, held):
    import numpy as np
    from magic_hour_subtitles.core.models import (Caption, FaceDirectionEvidence, FrameAnalysis, Placement,
                                                  PlacementPlan)
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video = VideoInfo(960, 540, 30, 4.)
    plans = analyze_captions([Caption([Word('steady', 0., .8)]), Caption([Word('steady', 1., 2.2)])])
    proposed = [PlacementPlan(p, Placement('FACE_LEFT' if i == 0 else 'FACE_RIGHT', 60 if i == 0 else 600,
                                           100, 400, 70), display_start=p.caption.start,
                              display_end=1. if i == 0 else 2.2) for i, p in enumerate(plans)]
    empty = np.zeros((90, 160), np.uint8)
    face = FaceDirectionEvidence((face_left / 960, .15, (face_left + 90) / 960, .4), 'frontal', .95)
    frames = [FrameAnalysis(i / 10, i, 160, 90, empty, empty, empty, scene_cut=i / 10 == cut,
                            face_directions=(face,) if i / 10 >= cut else ()) for i in range(23)]
    placed = PlacementPlanner(video, LayoutConfig(), production=True).hold_shot_placements(
        plans, frames, proposed, left_aligned=True)
    assert placed[1].placement.x == (60 if held else 600)
    assert placed[1].change_reason == ('shot-held:brief-cut-tail' if held else 'shot-conflict:face-overlap')


@pytest.mark.parametrize('spoken_until, face_left, x, reason', [
    (1.6, None, 60, 'shot-held:spoken-across-cut'),   # still spoken in the new shot: keep its spot
    (.9, None, 600, 'scene-cut'),                      # silent past the cut, so trimmed there
    (1.6, 40, 600, 'scene-cut'),                       # the carried spot covers the new shot's face
])
def test_a_block_spoken_across_a_cut_keeps_its_spot_for_that_shot(spoken_until, face_left, x, reason):
    import numpy as np
    from magic_hour_subtitles.core.models import (Caption, FaceDirectionEvidence, FrameAnalysis, Placement,
                                                  PlacementPlan)
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video = VideoInfo(960, 540, 30, 4.)
    plans = analyze_captions([Caption([Word('steady', 0., spoken_until)]), Caption([Word('steady', 1.7, 2.5)])])
    proposed = [PlacementPlan(p, Placement('FACE_LEFT' if i == 0 else 'FACE_RIGHT', 60 if i == 0 else 600,
                                           100, 300, 70), display_start=p.caption.start,
                              display_end=1.7 if i == 0 else 2.5) for i, p in enumerate(plans)]
    empty = np.zeros((90, 160), np.uint8)
    face = () if face_left is None else (
        FaceDirectionEvidence((face_left / 960, .15, (face_left + 90) / 960, .4), 'frontal', .95),)
    frames = [FrameAnalysis(i / 10, i, 160, 90, empty, empty, empty, scene_cut=i == 10,
                            face_directions=face if i >= 17 else ()) for i in range(26)]
    placed = PlacementPlanner(video, LayoutConfig(), production=True).hold_shot_placements(
        plans, frames, proposed, left_aligned=True)
    assert placed[1].placement.x == x and placed[1].change_reason == reason
    assert not placed[1].degraded


def test_left_pinned_shot_hold_keeps_the_top_left_corner():
    from magic_hour_subtitles.core.models import Caption, Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video = VideoInfo(960, 540, 30, 10.)
    plans = analyze_captions([Caption([Word('steady', float(i), i + .8)]) for i in range(2)])
    # A lower-half block that grows keeps where its first row starts (not its
    # bottom edge or centre, which would move a left-aligned start).
    proposed = [PlacementPlan(p, Placement('offset-center', 60, 300 if i == 0 else 280, 300 + 100 * i, 70 + 60 * i),
                              display_start=p.caption.start, display_end=p.caption.end)
                for i, p in enumerate(plans)]
    planner = PlacementPlanner(video, LayoutConfig(), production=True)
    held = planner.hold_shot_placements(plans, [], proposed, left_aligned=True)
    assert [(p.placement.x, p.placement.y) for p in held] == [(60, 300), (60, 300)]
    assert held[1].change_reason == 'shot-held'


def _focus(sizes_options, subject_left, *, frames=4):
    import numpy as np
    from types import SimpleNamespace
    from magic_hour_subtitles.core.models import FrameAnalysis
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    video = VideoInfo(1920, 1080, 30, 4.)
    empty = np.zeros((90, 160), np.uint8)
    analyses = [FrameAnalysis(i * .5, i, 160, 90, empty, empty, empty) for i in range(frames)]
    subject = np.zeros((432, 768), bool)
    subject[:, :round(subject_left * 768)] = True          # the subject fills the left of the frame
    maps = {f.timestamp: subject for f in analyses}
    captions = [SimpleNamespace(caption=SimpleNamespace(start=0.))]
    area = resolve_platform_safe_area(None, 1920, 1080)
    return PlacementPlanner(video, LayoutConfig(), production=True).focus_starts(
        captions, analyses, sizes_options, area, 54, 972, (115, 594), subject_maps=maps)


def test_focus_start_sits_beside_the_subject_in_clear_space():
    # Founder 2026-10-31: follow where the viewer looks, not a fixed corner.
    (start,), (option,) = _focus([[(500, 300)]], .55)
    assert option == 0 and start[0] >= .55 * 1920              # clear of the subject...
    assert start[0] < .55 * 1920 + .1 * 1920                    # ...and right beside it


def test_focus_takes_a_narrower_wrap_only_when_the_wide_one_cannot_clear_the_subject():
    wide, narrow = [(1000, 300)], [(560, 380)]
    (start,), (option,) = _focus([wide, narrow], .6)
    assert option == 1 and start[0] >= .6 * 1920
    (_,), (option,) = _focus([wide, narrow], .4)               # room for the authored wrap
    assert option == 0


def test_subject_frames_cover_every_shot_and_caption():
    from magic_hour_subtitles.core.models import FrameAnalysis
    from magic_hour_subtitles._1_understanding.subject_saliency import shot_sample_times
    frames = [FrameAnalysis(i * .5, i, 16, 9, None, None, None, scene_cut=i == 6) for i in range(12)]
    times = shot_sample_times(frames, per_shot=2, block_times=[1.4])
    assert times == [0., 1.5, 2.5, 3., 5.5]                     # shot ends, both shots, and the caption


def test_narrower_focus_wraps_are_landscape_only():
    from magic_hour_subtitles._3_creative.style.template_adaptation import narrower_compositions
    for video, count in ((VideoInfo(1920, 1080, 30, 8.), 3), (VideoInfo(720, 1280, 30, 8.), 0)):
        template, style, layout, plans = fixture(video)
        assert len(narrower_compositions(plans, template, style=style, layout=layout, video_info=video)) == count
