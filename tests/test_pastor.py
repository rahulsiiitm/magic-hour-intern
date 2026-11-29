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
from magic_hour_subtitles._3_creative.style.template_registry import (FINAL_TEMPLATE_IDS,
                                                     TEMPLATE_CATALOG, resolve_production_template)
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode

YELLOW, SOFT = '#F2E14C', '#FFFFFF'


def fixture(video=VideoInfo(1080, 1920, 30, 20.)):
    template = resolve_production_template(explicit_template='pastor').template
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    return template, video, style, layout


def plans_for(*phrases):
    return analyze_captions([Caption([Word(t, i * 3 + j * .3, i * 3 + (j + 1) * .3)
                                      for j, t in enumerate(text.split())])
                             for i, text in enumerate(phrases)])


def test_support_keeps_I_and_spoken_runs_around_the_headline():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import compile_stressed_headline_treatments
    template, video, style, layout = fixture()
    # Isolate one admitted headline to test its surrounding spoken runs.
    template = replace(template, hero_fraction=1.)
    plan = replace(plans_for('I break bad habits today')[0], primary_span=(3,), dynamic_hero_index=3, hero_score=19.)
    out = compile_stressed_headline_treatments([plan], template, style=style, layout=layout, video_info=video)[0]
    # Spoken order: support before the headline above it, after it below.
    assert [row.indices for row in out.resolved_lines] == [(0,1,2), (3,), (4,)]
    assert [row.gap_after_em > 0 for row in out.resolved_lines] == [True, True, False]
    assert out.caption.words == plan.caption.words
    texts = [w.text for w in LayoutEngine(video,style,layout).build_dynamic_states([out])[-1].rendered_words]
    assert 'I' in texts and 'HABITS' in texts


def test_reading_line_shot_lock_keeps_top_edge_through_size_and_clear_face_changes():
    import numpy as np
    from dataclasses import replace
    from magic_hour_subtitles.core.models import FaceDirectionEvidence, FrameAnalysis
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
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
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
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


@pytest.mark.parametrize('video', [VideoInfo(960,540,30,2.), VideoInfo(540,960,30,2.)])
def test_masked_person_without_a_face_pushes_the_top_line_off_their_head(video):
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    plans = analyze_captions([Caption([Word('near',0.,1.5)])])
    rows, cols = (90,160) if video.width > video.height else (160,90)
    empty = np.zeros((rows,cols),dtype=np.uint8)
    person = empty.copy()
    # A masked hero from the top line down: the person mask sees them, YuNet does not.
    person[int(.12*rows):int(.9*rows), int(.35*cols):int(.75*cols)] = 255
    frames = [FrameAnalysis(i*.2,i,cols,rows,person,empty,empty) for i in range(10)]
    area = resolve_platform_safe_area(None,video.width,video.height)
    size = [(round(.3*video.width), round(.12*video.height))]

    def place(avoid):
        planner = PlacementPlanner(video,LayoutConfig(),production=True,person_head_avoidance=avoid)
        return planner.plan_reading_line(plans,frames,size,safe_area=area,anchor=('top',.07),
                                         face_overlap=.01,lock_shot=True)[0]

    # Top 40% of the person, never taller than the person is wide.
    head_bottom = .12*video.height + min(.4*.78*video.height, .4*video.width)
    assert place(False).placement.y + place(False).placement.height > .12*video.height
    avoided = place(True)
    assert avoided.person_present and avoided.change_reason == 'face-occlusion-shift'
    assert avoided.placement.y >= head_bottom


def test_held_shot_releases_a_position_over_a_faceless_person_head():
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video = VideoInfo(960,540,30,10.)
    plans = plans_for('one steady line','another steady line')
    empty = np.zeros((90,160),dtype=np.uint8)
    person = empty.copy()
    person[10:80, 60:110] = 255
    # The person enters after the first block: holding its top line would cover their head.
    frames = [FrameAnalysis(t,int(t*30),160,90,person if t >= 3 else empty,empty,empty)
              for t in np.arange(0.,6.,.25)]
    proposed = [PlacementPlan(p,Placement('lower-center',330,40 if i == 0 else 420,300,70),
                              display_start=p.caption.start,display_end=p.caption.end)
                for i,p in enumerate(plans)]
    held = PlacementPlanner(video,LayoutConfig(),production=True,
                            person_head_avoidance=True).hold_shot_placements(plans,frames,proposed)
    assert held[1].placement.y == 420
    assert held[1].change_reason == 'shot-conflict:person-head-overlap'
    # Without the person mask evidence the old held line stays.
    kept = PlacementPlanner(video,LayoutConfig(),production=True).hold_shot_placements(plans,frames,proposed)
    assert kept[1].placement.y == 40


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


def test_across_cuts_one_home_is_kept_and_a_conflict_moves_only_its_block():
    import numpy as np
    from magic_hour_subtitles.core.models import FrameAnalysis, Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video=VideoInfo(960,540,30,10.)
    plans=plans_for('one steady line','another steady line','last steady line')
    empty=np.zeros((90,160),dtype=np.uint8)
    # A cut before every block after the first.
    frames=[FrameAnalysis(p.caption.start,i,160,90,empty,empty,empty,scene_cut=i > 0) for i,p in enumerate(plans)]
    proposed=[PlacementPlan(p,Placement('offset-center',300,310 if i == 0 else 80,300,70),
                            display_start=p.caption.start,display_end=p.caption.end)
              for i,p in enumerate(plans)]
    planner=PlacementPlanner(video,LayoutConfig(),production=True)
    per_shot=planner.hold_shot_placements(plans,frames,proposed)
    assert [p.placement.y for p in per_shot] == [310,80,80]
    held=planner.hold_shot_placements(plans,frames,proposed,across_cuts=True)
    assert [p.placement.y for p in held] == [310,310,310]
    second=plans[1].caption.start

    def violation(context,placement,**_):
        return 'face-overlap' if context['start'] <= second < context['end'] and placement.y == 310 else None
    with patch.object(planner,'_face_side_violation',side_effect=violation):
        moved=planner.hold_shot_placements(plans,frames,proposed,across_cuts=True)
    assert [p.placement.y for p in moved] == [310,80,310]
    assert moved[1].change_reason == 'shot-conflict:face-overlap'
    assert moved[2].change_reason == 'shot-held'


def test_pastor_holds_one_home_and_moves_only_for_verified_faces():
    template=TEMPLATE_CATALOG['pastor']
    assert template.hold_position_per_shot and template.hold_position_across_cuts
    assert not template.person_head_avoidance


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


@pytest.mark.parametrize('home_cover,own_cover,expected', [(.30, .03, 310), (.03, .30, 80), (.10, .09, 80)])
def test_home_across_cuts_is_kept_only_when_it_covers_no_more_face(home_cover, own_cover, expected):
    from magic_hour_subtitles.core.models import Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video=VideoInfo(960,540,30,10.)
    plans=plans_for('one steady line','another steady line')
    # The home (first block) is at the top; the second block's own spot is lower.
    proposed=[PlacementPlan(p,Placement('offset-center',300,80 if i == 0 else 310,300,70),
                            display_start=p.caption.start,display_end=p.caption.end)
              for i,p in enumerate(plans)]
    planner=PlacementPlanner(video,LayoutConfig(),production=True)
    with patch.object(planner,'_face_side_violation',return_value='face-overlap'),          patch.object(planner,'_face_coverage',
                      side_effect=lambda placement,frames: home_cover if placement.y == 80 else own_cover):
        held=planner.hold_shot_placements(plans,[],proposed,across_cuts=True)
        per_shot=planner.hold_shot_placements(plans,[],proposed)
    assert held[1].placement.y == expected
    # Without a home across cuts the shot still holds, whatever the areas.
    assert per_shot[1].placement.y == 80


@pytest.mark.parametrize('blocked', [False, True])
def test_lower_blocks_of_a_shot_share_a_bottom_line_unless_it_adds_a_conflict(blocked):
    from magic_hour_subtitles.core.models import Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video=VideoInfo(960,540,30,12.)
    plans=plans_for('the home line','one lower line','a taller lower block','another lower line')
    # Home at the top, then three lower blocks that each chose their own height.
    boxes=[(40,70),(320,60),(330,130),(350,60)]
    proposed=[PlacementPlan(p,Placement('offset-center',300,y,300,h),display_start=p.caption.start,
                            display_end=p.caption.end) for p,(y,h) in zip(plans,boxes)]
    planner=PlacementPlanner(video,LayoutConfig(),production=True)

    def violation(context,placement,bounds_only=False):
        if bounds_only:
            return None
        if placement.y < 100:
            return 'face-overlap' if context['start'] >= plans[1].caption.start else None
        # With ``blocked``, source text forbids the first lower block from moving.
        own_bottom = placement.y + placement.height == 380
        return 'occupancy' if blocked and context['start'] < plans[2].caption.start and not own_bottom else None

    with patch.object(planner,'_face_side_violation',side_effect=violation), \
         patch.object(planner,'_face_coverage',return_value=0.):
        held=planner.hold_shot_placements(plans,[],proposed,across_cuts=True)
        per_shot=planner.hold_shot_placements(plans,[],proposed)
    bottoms=[p.placement.y+p.placement.height for p in held]
    assert held[0].placement.y == 40
    assert len(set(bottoms[1:])) == 1 if not blocked else bottoms[1] == 380
    assert [p.placement.height for p in held] == [h for _,h in boxes]
    # Ezra's per-shot hold does not use the shared line.
    assert not any('shared-lower-line' in p.change_reason for p in per_shot)


def test_a_second_face_seen_in_only_one_frame_is_ignored_for_the_speaker_side():
    import numpy as np
    from magic_hour_subtitles.core.models import FaceDirectionEvidence, FrameAnalysis
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import _without_flicker_faces
    empty = np.zeros((90,160),dtype=np.uint8)
    speaker = FaceDirectionEvidence((.35,.15,.48,.50),'frontal',.94)
    hand = FaceDirectionEvidence((.12,.64,.24,.95),'frontal',.71)
    guest = FaceDirectionEvidence((.70,.20,.80,.48),'frontal',.90)

    def frame(n,*faces,cut=False):
        return FrameAnalysis(n*.4,n,160,90,empty,empty,empty,scene_cut=cut,face_directions=faces)

    # The hand reads as a face once; a real second person is found again.
    frames = [frame(0,speaker),frame(1,speaker,hand),frame(2,speaker),
              frame(6,speaker,guest),frame(7,speaker,guest),
              # Seen again only across a cut: not the same shot.
              frame(12,speaker,hand),frame(13,speaker,hand,cut=True)]
    counts = [len(f.face_directions) for f in _without_flicker_faces(frames)]
    assert counts == [1,1,1,2,2,1,1]
    assert all(f.face_directions[0] is speaker for f in _without_flicker_faces(frames))


def stress(plans, winners):
    """Measured acoustic evidence selecting ``winners[i]`` in block ``i``."""
    return tuple(tuple(WordProminence(k, w.text, .8, .8, 0., 0., SemanticFontRole.BASE,
                                      selected=k == winners[i], acoustic_confidence=1.,
                                      reasons=('stress:measured',))
                       for k, w in enumerate(p.caption.words)) for i, p in enumerate(plans))


def test_identity_fonts_palette_and_redline_speech_grammar():
    template, _, style, layout = fixture()
    redline = TEMPLATE_CATALOG['redline_kinetic']
    assert 'pastor' in FINAL_TEMPLATE_IDS
    assert FONT_REGISTRY[template.preset.hero_font].family == 'Passion One'
    assert FONT_REGISTRY[template.preset.primary_font].family == 'Outfit'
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
    assert template.keyframe_motion == 'pastor_fade' and template.frame_exact_export


def test_about_one_block_in_three_becomes_a_headline():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import (
        HEADLINE_BLOCK_INTERVAL, HEADLINE_MIN_GAP_SECONDS, MIN_HEADLINE_SUPPORT_RATIO,
        compile_stressed_headline_treatments)
    # Landscape: cadence is under test, not a long word's fit in a narrow frame.
    template, video, style, layout = fixture(VideoInfo(1920, 1080, 30, 20.))
    plans = [replace(p, primary_span=(1,), dynamic_hero_index=1, hero_score=19.-i*.1)
             for i,p in enumerate(plans_for(*(['steady progress today']*20)))]
    out = compile_stressed_headline_treatments(plans,template,style=style,layout=layout,video_info=video)
    picked = [i for i,p in enumerate(out) if p.primary_span]
    # Never on consecutive blocks: a giant word must not swap in block after block.
    assert len(picked) == 7
    assert all(b-a >= HEADLINE_BLOCK_INTERVAL for a,b in zip(picked, picked[1:]))
    assert all(out[b].caption.start-out[a].caption.start >= HEADLINE_MIN_GAP_SECONDS
               for a,b in zip(picked, picked[1:]))
    # Redline's strongest hero ranks first and keeps its HERO label.
    assert picked[0] == 0 and out[0].design_intensity == 'HERO'
    for p in out:
        assert p.caption.words == plans[out.index(p)].caption.words
        for k,role in enumerate(p.resolved_word_styles):
            assert role.color == (YELLOW if k in p.primary_span else SOFT)
        if p.primary_span:
            assert p.primary_span == (1,) and p.design_intensity in ('HERO', 'ACCENT')
            # Every headline stays clearly bigger than its support.
            assert p.resolved_word_styles[1].scale >= MIN_HEADLINE_SUPPORT_RATIO
        else:
            assert p.design_intensity == 'BASE'
    assert out == adapt_template_plans(out,template,style=style,layout=layout,video_info=video)


def test_a_headline_that_would_only_flash_goes_to_another_block():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import select_headline_blocks

    def block(*timed):
        plan = analyze_captions([Caption([Word(t, a, b) for t, a, b in timed])])[0]
        return replace(plan, primary_span=(len(timed) - 1,), dynamic_hero_index=len(timed) - 1, hero_score=19.)

    # "years" is spoken .2 s before the next block takes over; "habits" stays .9 s.
    flash = block(('many', 0., .8), ('years', .8, 1.))
    readable = block(('better', 8., 8.3), ('habits', 8.3, 8.6))
    following = block(('discipline', 1., 1.5))
    last = block(('progress', 9.2, 10.))
    plans = [flash, following, readable, last]
    assert select_headline_blocks(plans[:2]) == {1}
    chosen = select_headline_blocks(plans)
    assert chosen and 0 not in chosen


def test_headline_companions_and_unaccented_blocks():
    from dataclasses import replace
    power, little, go, habit = plans_for('the power of ambition', 'it is so', 'go', 'you have the habit')
    # "power" and "ambition" are not adjacent; a stopword never joins the headline.
    assert headline_indices(replace(power, primary_span=(1,), dynamic_hero_index=1)) == (1,)
    # A block without content words has no headline, even when a word was stressed.
    assert headline_indices(replace(little, primary_span=(1,), dynamic_hero_index=1)) == ()
    assert headline_indices(replace(go, primary_span=(), dynamic_hero_index=None)) == ()
    # A stressed function word ("have") hands the headline to the strongest content word.
    assert headline_indices(replace(habit, primary_span=(1,), dynamic_hero_index=1)) == (3,)
    # Without a stress winner the strongest measured content word leads.
    unstressed = replace(power, primary_span=(), dynamic_hero_index=None)
    words = unstressed.caption.words
    scores = {(w.text, w.start, w.end): .9 if w.text == 'power' else .2 for w in words}
    assert headline_indices(unstressed, scores) == (1,)
    assert headline_indices(unstressed) == (3,)  # unmeasured: the longest content word
    # Weak headline words lead only blocks without a content word, and may join one.
    anyone, car = plans_for("don't tell anyone", 'my first car')
    assert headline_indices(replace(anyone, primary_span=(0,), dynamic_hero_index=0)) == (2,)
    assert headline_indices(replace(car, primary_span=(), dynamic_hero_index=None)) == (1, 2)
    # "else" is weak: it never leads a block that has a content word.
    (anything,) = plans_for('something else entirely')
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import headline_key
    assert headline_key(replace(anything, primary_span=(1,), dynamic_hero_index=1)) == 2


def test_filler_and_neighbouring_blocks_stay_support_only():
    template,video,style,layout = fixture(VideoInfo(1920, 1080, 30, 20.))
    plans = plans_for('that we,','build better habits','every morning')
    out = adapt_template_plans(plans,template,stress(plans,(0,0,0)),style=style,layout=layout,video_info=video)
    assert [w for p in out for w in p.caption.words] == [w for p in plans for w in p.caption.words]
    # One headline in three blocks: the strongest content word ("morning"
    # outranks "build"); filler never headlines.
    assert [p.primary_span for p in out] == [(), (), (1,)]
    assert [p.design_intensity for p in out] == ['BASE', 'BASE', 'ACCENT']
    assert all(len(p.caption.words)<=4 for p in out)

def test_blocks_without_stress_evidence_never_headline():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import compile_stressed_headline_treatments
    template,video,style,layout = fixture()
    plans = [replace(p, primary_span=(), dynamic_hero_index=None) for p in plans_for('build better habits','every morning')]
    out = compile_stressed_headline_treatments(plans,template,style=style,layout=layout,video_info=video)
    assert all(not p.primary_span and p.design_intensity == 'BASE' for p in out)


def test_admitted_headline_keeps_hierarchy_and_fits_safe_canvas():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import (
        MIN_HEADLINE_SUPPORT_RATIO, compile_stressed_headline_treatments)
    for video in (VideoInfo(720,1280,30,10.),VideoInfo(1920,1080,30,10.)):
        template,video,style,layout = fixture(video)
        plan = replace(plans_for('make good habits')[0],primary_span=(1,),dynamic_hero_index=1,hero_score=19.)
        out = compile_stressed_headline_treatments([plan],replace(template,hero_fraction=1.),
            style=style,layout=layout,video_info=video)[0]
        engine = LayoutEngine(video,style,layout,composition_policy=template.composition)
        assert engine.measure_dynamic_caption(out)[0] <= engine.area_width
        # The content word "habits" leads; weak "good" joins only while the pair
        # keeps twice the support size, otherwise it returns to support.
        head = out.primary_span
        assert head in ((2,), (1, 2))
        styles = out.resolved_word_styles
        support = max(styles[i].scale for i in range(3) if i not in head)
        # A companion stays only at twice the support; a lone headline is
        # width-fitted and never below the hierarchy minimum (portrait
        # "HABITS" is about 1.5x the 7.75% support).
        assert min(styles[i].scale for i in head) >= (2 if len(head) == 2 else MIN_HEADLINE_SUPPORT_RATIO) * support


def test_landing_accent_splits_into_its_own_headline_block():
    template, video, style, layout = fixture(VideoInfo(1920, 1080, 30, 20.))
    plans = plans_for('this is the power of ambition')
    adapted = adapt_template_plans(plans, template, stress(plans, (5,)), style=style, layout=layout,
                                   video_info=video)
    # Redline's punch split: the lead-in stays quiet, the landing word is alone.
    assert [[w.text for w in p.caption.words] for p in adapted] == [
        ['this', 'is', 'the', 'power', 'of'], ['ambition']]
    # Only one of two adjacent blocks headlines: the landing word.
    assert adapted[0].design_intensity == 'BASE' and not adapted[0].primary_span
    assert adapted[1].primary_span == (0,) and adapted[1].design_intensity == 'ACCENT'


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
    # The landing word split off; the lead-in's wide support wraps into as many
    # rows as the template allows before it shrinks.
    assert [len(p.resolved_lines) for p in adapted] == [3, 1, 1]
    # Three adjacent blocks share one headline: the strongest content word.
    assert [p.primary_span for p in adapted] == [(), (), (0,)]


def test_pastor_motion_is_a_short_readable_fade_without_overshoot():
    plan=resolve_motion_preset('pastor_fade')
    assert not validate_keyframe_motion_plan(plan) and not onset_readability_errors(plan)
    extent=motion_extent(plan)
    assert extent.max_scale == 1.
    assert extent.dy_em == (0.,0.) and extent.dx_em == (0.,0.)
    assert all(name == 'opacity' for t in plan.tracks for k in t.keyframes for name,value in k.values)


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
    assert loaded.template_id == 'pastor' and loaded.template_revision == 9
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
    assert not _legible(tiny, plan)  # support below its authored size
    # Narrow pockets may reduce only the headline, never support.
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import (
        MIN_HEADLINE_SUPPORT_RATIO, _fit_close_up_block)
    narrow = _fit_close_up_block(plan, video, style, layout, template.composition, max_width=round(.18 * 1920))
    for k, (n, a) in enumerate(zip(narrow.resolved_word_styles, plan.resolved_word_styles)):
        if k not in plan.primary_span:
            assert n.scale == a.scale == 1.
        else:
            assert MIN_HEADLINE_SUPPORT_RATIO * .999 <= n.scale <= a.scale


def test_close_up_fits_exact_minimum_headline_without_shrinking_support():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import (
        compile_stressed_headline_treatments, _fit_close_up_block, _scale_headline)
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import MIN_HEADLINE_SUPPORT_RATIO
    template, video, style, layout = fixture(VideoInfo(1886,1060,30,12.))
    # A word whose landscape headline clears the minimum ratio of its support.
    source = replace(plans_for('all of my mates')[0], primary_span=(3,), dynamic_hero_index=3)
    plan = compile_stressed_headline_treatments([source], template, style=style, layout=layout, video_info=video)[0]
    engine = LayoutEngine(video,style,layout,composition_policy=template.composition)
    minimum = _scale_headline(plan, MIN_HEADLINE_SUPPORT_RATIO/plan.resolved_word_styles[3].scale)
    width = engine.measure_dynamic_caption(minimum)[0]
    fitted = _fit_close_up_block(plan,video,style,layout,template.composition,max_width=width)
    assert fitted.resolved_word_styles[3].scale == pytest.approx(MIN_HEADLINE_SUPPORT_RATIO)
    assert [w.scale for w in fitted.resolved_word_styles[:3]] == [1.,1.,1.]
    assert engine.measure_dynamic_caption(fitted)[0] <= width
    assert fitted.caption.words == source.caption.words


# 313 px sits below the block at its full headline (315): a height-only
# failure the minimum-headline pass resolves. 420 px is narrower than the
# block even at its minimum headline (446), so that headline must go.
@pytest.mark.parametrize('pocket,height,headline,band', [
    (800,1000,True,False), (1000,313,True,False),
    (420,1000,False,False), (10,1000,True,False),
    (800,1000,True,True), (420,1000,False,True)])
def test_epoch_fits_or_demotes_blocking_headline_before_lower_line(pocket,height,headline,band):
    from dataclasses import replace
    from magic_hour_subtitles.core.models import Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import (
        compile_stressed_headline_treatments, plan_stressed_headline_face_side)
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    template,video,style,layout = fixture(VideoInfo(1886,1060,30,12.))
    sources = plans_for('all of my mates', 'we can', 'go now')
    sources[0] = replace(sources[0],primary_span=(3,),dynamic_hero_index=3)
    plans = compile_stressed_headline_treatments(sources,template,style=style,layout=layout,video_info=video)
    engine = LayoutEngine(video,style,layout,composition_policy=template.composition)
    reading = [PlacementPlan(p,Placement('bottom-center',0,700,500,300),person_present=True,
                             degraded=True,change_reason='face-occlusion-least-bad') for p in plans]
    # Model the shared epoch's maximum-box contract: a single wide block rejects
    # every block. Real face geometry and shot hold are covered by planner tests.
    def place(self, captions, analyses, sizes):
        fits = max(w for w,h in sizes) <= pocket and max(h for w,h in sizes) <= height
        return [replace(reading[i],caption_plan=p,placement=Placement('FACE_RIGHT' if fits and not band else 'bottom-center',
                        1000,300,w,h), degraded=not fits,change_reason='stable-face-side')
                for i,(p,(w,h)) in enumerate(zip(captions,sizes))]
    contexts = [{'speaker_ambiguous':False} for _ in plans]
    with patch.object(PlacementPlanner,'fixed_face_side_epochs',return_value=[(list(range(3)),contexts)]), patch.object(
            PlacementPlanner,'fixed_face_side_fits',side_effect=lambda group,size,side: not band and size[0] <= pocket and size[1] <= height), patch.object(
            PlacementPlanner,'fixed_face_side_fallback',
            side_effect=lambda group,size: (None, band and size[0] <= pocket and size[1] <= height, None)), patch.object(
            PlacementPlanner,'plan_fixed_face_side',place), patch(
            'magic_hour_subtitles._3_creative.placement.placement.single_confident_face',return_value=True):
        out,placed=plan_stressed_headline_face_side(plans,template,style=style,layout=layout,video_info=video,
            analyses=[],occupancy_track=None,safe_area=None,reading_line=reading,measure=engine.measure_dynamic_caption)
    assert [p.caption.words for p in out] == [p.caption.words for p in plans]
    assert not out[1].primary_span and not out[2].primary_span  # no budget reassignment
    if pocket == 10:
        assert all(p.degraded for p in placed)
        assert out[0].primary_span == plans[0].primary_span  # original fallback preserved
    else:
        assert all(p.placement.name == ('bottom-center' if band else 'FACE_RIGHT') and not p.degraded for p in placed)
        assert bool(out[0].primary_span) == headline
        assert all(w.scale == 1. for p in out for k,w in enumerate(p.resolved_word_styles) if k not in p.primary_span)
        if pocket == 420:
            mode = 'close-up-band' if band else 'face-side'
            assert f'pastor:{mode}:headline-demoted' in out[0].prominence_reasons
        elif band:
            assert not any('headline-demoted' in r for p in out for r in p.prominence_reasons)
            assert all(any(r.startswith('pastor:close-up-band:width=') for r in p.prominence_reasons) for p in out)


def test_headline_fades_only_when_spoken():
    from dataclasses import replace
    from fractions import Fraction
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import compile_stressed_headline_treatments
    from magic_hour_subtitles._4_layout.keyframe_sampling import animate_caption_states
    template,video,style,layout=fixture()
    source=replace(plans_for('you can build habits')[0],primary_span=(2,),dynamic_hero_index=2,hero_score=19.)
    plan=compile_stressed_headline_treatments([source],replace(template,hero_fraction=1.),
        style=style,layout=layout,video_info=video)[0]
    raw=LayoutEngine(video,style,layout,composition_policy=template.composition).build_dynamic_states([plan])
    states,_=animate_caption_states(raw,[plan],template.keyframe_motion,rate=Fraction(30),
        video_duration=video.duration,font_size=style.font_size)
    assert 'BUILD' not in {w.text for w in states[0].rendered_words}
    onset=min(s.start for s in states if any(w.text=='BUILD' for w in s.rendered_words))
    assert abs(onset-source.caption.words[2].start)<=1/30
    drawn=[w for s in states for w in s.rendered_words if w.text=='BUILD']
    assert len({w.scale for w in drawn})==1
    assert min(w.opacity for w in drawn)>=.65 and max(w.opacity for w in drawn)==1.


def test_support_has_explicit_phone_sizes_in_both_orientations():
    for video,ratio in ((VideoInfo(1280,720,24,10.),.09375),(VideoInfo(720,1280,24,10.),.0775)):
        template,video,style,layout=fixture(video)
        assert style.font_size == round(video.height*ratio)


def test_shot_that_cannot_sit_beside_the_face_takes_one_safe_band_not_the_face_line():
    from dataclasses import replace
    from magic_hour_subtitles.core.models import Placement, PlacementPlan
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import (
        compile_stressed_headline_treatments, plan_stressed_headline_face_side)
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    template,video,style,layout = fixture(VideoInfo(1886,1060,30,12.))
    sources = plans_for('all of my brothers', 'we can', 'go now')
    sources[0] = replace(sources[0],primary_span=(3,),dynamic_hero_index=3)
    plans = compile_stressed_headline_treatments(sources,template,style=style,layout=layout,video_info=video)
    engine = LayoutEngine(video,style,layout,composition_policy=template.composition)
    # The reading line could only hold a degraded spot across the face.
    reading = [PlacementPlan(p,Placement('offset-center',0,500,500,300),person_present=True,
                             degraded=True,change_reason='face-occlusion-least-bad',
                             display_start=0.,display_end=12.) for p in plans]
    import numpy as np
    from magic_hour_subtitles.core.models import FaceDirectionEvidence, FrameAnalysis
    empty = np.zeros((90,160),np.uint8)
    face = FaceDirectionEvidence((.05,.5,.2,.75),'right',.95)
    analyses = [FrameAnalysis(t,int(t*30),160,90,empty,empty,empty,face_directions=(face,)) for t in (1.,5.,9.)]
    def place(self, captions, analyses, sizes):
        return [replace(reading[i],caption_plan=p,placement=Placement('bottom-center',0,700,w,h),degraded=True)
                for i,(p,(w,h)) in enumerate(zip(captions,sizes))]
    band = lambda group,size: (Placement('bottom-center',300,760,size[0],size[1],'center'), True, None)
    def place(self, captions, analyses, sizes):
        return [replace(reading[i],caption_plan=p,placement=Placement('bottom-center',0,700,w,h),degraded=True)
                for i,(p,(w,h)) in enumerate(zip(captions,sizes))]
    contexts = [{'speaker_ambiguous':False} for _ in plans]
    with patch.object(PlacementPlanner,'fixed_face_side_epochs',return_value=[(list(range(3)),contexts)]), patch.object(
            PlacementPlanner,'fixed_face_side_fits',return_value=False), patch.object(
            PlacementPlanner,'fixed_face_side_fallback',side_effect=band), patch.object(
            PlacementPlanner,'plan_fixed_face_side',place), patch(
            'magic_hour_subtitles._3_creative.placement.placement.single_confident_face',return_value=True):
        out,placed=plan_stressed_headline_face_side(plans,template,style=style,layout=layout,video_info=video,
            analyses=analyses,occupancy_track=None,safe_area=None,reading_line=reading,measure=engine.measure_dynamic_caption)
    assert all(p.placement.name == 'bottom-center' and not p.degraded for p in placed)
    assert {p.placement.y for p in placed} == {760}  # one top edge for the whole shot
    assert all('pastor:shot-safe-band' in p.prominence_reasons for p in out)
    assert out[0].primary_span == plans[0].primary_span  # the headline is kept


def test_headline_font_is_bundled_passion_one_black_with_open_license():
    template, *_ = fixture()
    font = FONT_REGISTRY[template.preset.hero_font]
    assert (font.family, font.license, font.is_alias) == ('Passion One', 'OFL-1.1', False)
    assert font.path.is_file() and font.path.name == 'PassionOne-Black.ttf'
    assert (font.path.parent.parent / font.license_file).is_file()


def test_support_keeps_brands_and_proper_nouns():
    # Founder 2026-10-31: "asus" should read "ASUS". Brands, acronyms and product
    # codes keep their spelling in the lowercase support, as does a mid-sentence
    # capital; a sentence-initial capital still lowers.
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import compile_stressed_headline_treatments
    from magic_hour_subtitles._4_layout.layout import LayoutEngine
    template, video, style, layout = fixture()
    plans = plans_for('This is the brand new', 'ASUS ROG laptop.', 'You have the new',
                      'Intel Panther Lake', '386H processor')
    out = compile_stressed_headline_treatments(plans, template, style=style, layout=layout, video_info=video)
    support, headlines = set(), set()
    for plan in out:
        tokens = LayoutEngine(video, style, layout)._resolved_plan_engine(plan)._dynamic_display_tokens(plan)
        for k, token in enumerate(tokens):
            (headlines if k in plan.primary_span else support).add(token.text.rstrip('.'))
    assert {'this', 'is', 'the', 'you', 'have', 'laptop', 'processor'} <= support
    # Each brand shows as spoken in the support unless it is the headline.
    for brand in ('ASUS', 'ROG', 'Intel', 'Panther', 'Lake', '386H'):
        assert brand in support or brand.upper() in headlines


def test_keeps_proper_case_and_product_codes_are_headline_words():
    from magic_hour_subtitles._3_creative.typography.display_text import keeps_proper_case, sentence_start_flags
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import _content_word
    assert keeps_proper_case('ASUS', True) and keeps_proper_case('386H', True) and keeps_proper_case('iPhone', True)
    assert keeps_proper_case('Intel', False) and not keeps_proper_case('This', True)
    assert not keeps_proper_case('laptop', False)
    assert sentence_start_flags(['Hi', 'there.', 'It', 'works', '"now."', 'So']) == [
        True, False, True, False, False, True]
    assert _content_word('386H') and _content_word('LG') and not _content_word('a')


def test_a_headline_never_reads_the_same_size_as_its_support():
    # Rahul 2026-11-29: "ACTUAL" drew smaller than its support once support
    # grew; highlights must stay, clearly bigger than the words around them.
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import (
        MIN_HEADLINE_SUPPORT_RATIO, MIN_SUPPORT_SHARE, compile_stressed_headline_treatments)
    template, video, style, layout = fixture()
    template = replace(template, hero_fraction=1.)
    # Portrait "PROGRESS" fills the width at about the support size: the
    # headline stays and only this block's support shrinks.
    plan = replace(plans_for('steady progress today')[0], primary_span=(1,), dynamic_hero_index=1, hero_score=19.)
    out = compile_stressed_headline_treatments([plan], template, style=style, layout=layout, video_info=video)[0]
    support = max(w.scale for k, w in enumerate(out.resolved_word_styles) if k not in out.primary_span)
    assert out.primary_span == (1,) and MIN_SUPPORT_SHARE * .999 <= support < 1.
    assert out.resolved_word_styles[1].scale >= MIN_HEADLINE_SUPPORT_RATIO * .999 * support
    assert any(r.startswith('pastor:support-shrunk-for-headline') for r in out.prominence_reasons)
    # A short word needs no help: full-size support under a bigger headline.
    plan = replace(plans_for('break bad habits now')[0], primary_span=(2,), dynamic_hero_index=2, hero_score=19.)
    out = compile_stressed_headline_treatments([plan], template, style=style, layout=layout, video_info=video)[0]
    support = max(w.scale for k, w in enumerate(out.resolved_word_styles) if k not in out.primary_span)
    assert out.primary_span == (2,) and support >= .9
    assert out.resolved_word_styles[2].scale >= MIN_HEADLINE_SUPPORT_RATIO * .999 * support


def test_long_portrait_support_wraps_before_it_shrinks():
    # Rahul 2026-11-29: portrait support sizes varied from block to block.
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.stressed_headline_treatments import compile_stressed_headline_treatments
    template, video, style, layout = fixture()
    plan = replace(plans_for('on the Wednesday to get')[0], primary_span=(), dynamic_hero_index=None)
    out = compile_stressed_headline_treatments([plan], template, style=style, layout=layout, video_info=video)[0]
    # Three rows instead of two: only "Wednesday" alone, wider than the safe
    # width, still trims it (0.89; two rows shrank it to 0.56).
    assert [row.indices for row in out.resolved_lines] == [(0, 1), (2,), (3, 4)]
    assert all(w.scale > .85 for w in out.resolved_word_styles)
