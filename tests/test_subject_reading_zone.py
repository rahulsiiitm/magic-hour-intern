"""Opt-in subject reading zones do not make layout changes during speech."""
from dataclasses import replace
import numpy as np
from magic_hour_subtitles.core.models import Caption, CaptionPlan, CaptionStyle, FrameAnalysis, LayoutConfig, Tone, VideoInfo, Word
from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner


def fixture():
    video = VideoInfo(1000, 600, 30., 6.)
    layout = LayoutConfig(margin_x=80, margin_y=40)
    empty = np.zeros((60, 100), dtype=np.uint8)
    person = empty.copy(); person[12:58, 48:75] = 255
    face = empty.copy(); face[12:30, 48:65] = 255
    frames = [FrameAnalysis(float(i), i*30, 100, 60, person, empty, empty,
                            person_confidence=.9 if i != 2 else .3,
                            face_map=face, face_boxes=((.48,.2,.65,.5),)) for i in range(6)]
    plans = [CaptionPlan(Caption([Word('word', float(i), i+.8)]), Tone.NEUTRAL, (),
                         CaptionStyle('#FFFFFF','#FD060A','#FD060A')) for i in range(6)]
    sizes = [(120,50),(180,90),(230,100),(150,50),(230,70),(140,50)]
    return video,layout,frames,plans,sizes


def test_complete_block_footprint_confidence_flicker_and_geometry_are_stable():
    video,layout,frames,plans,sizes = fixture()
    planner = PlacementPlanner(video,layout,production=True,subject_reading_zone=True)
    a = planner.plan(plans,frames,sizes)
    assert a == planner.plan(plans,frames,sizes)
    assert len({p.placement.name for p in a}) == 1
    assert a[0].placement.name.startswith('FACE_')
    assert [(p.placement.width,p.placement.height) for p in a] == sizes
    # Right-aligned left-aside blocks retain a stable face-side edge even when
    # their complete measured widths differ. No shot-wide maximum substitutes
    # the current block's footprint.
    assert len({p.placement.x+p.placement.width for p in a}) == 1
    assert all(p.caption_plan is plans[i] for i,p in enumerate(a))
    for p in a:
        q=p.placement
        assert layout.margin_x <= q.x and q.x+q.width <= video.width-layout.margin_x
        assert layout.margin_y <= q.y and q.y+q.height <= video.height-layout.margin_y


def test_unknown_or_multiple_people_cannot_claim_a_speaker():
    video,layout,frames,plans,sizes = fixture()
    planner = PlacementPlanner(video,layout,production=True,subject_reading_zone=True)
    for evidence in ([replace(f,face_boxes=()) for f in frames],
                     [replace(f,face_boxes=(*f.face_boxes,(.1,.2,.3,.5))) for f in frames],
                     [replace(f,person_confidence=.2) for f in frames]):
        assert not planner._subject_candidates((230,100),evidence)
        assert all(not p.placement.name.startswith('FACE_') for p in planner.plan(plans,evidence,sizes))


def test_clamping_cannot_put_aside_text_across_a_face():
    video,layout,frames,_,_ = fixture()
    planner = PlacementPlanner(video,layout,production=True,subject_reading_zone=True)
    assert planner._subject_candidates((800,300),frames) == []


def test_other_templates_keep_per_caption_footprint_and_candidate_vocabulary():
    video,layout,frames,plans,sizes = fixture()
    result = PlacementPlanner(video,layout,production=True).plan(plans,frames,sizes)
    assert [p.placement.width for p in result] == [w for w,h in sizes]
    assert all(not p.placement.name.startswith('FACE_') for p in result)


def test_scene_cut_releases_zone_only_at_next_caption_boundary():
    video,layout,frames,plans,sizes = fixture()
    # A new shot has a person on the opposite side; current blocks remain whole.
    flipped = []
    for f in frames:
        flipped.append(replace(f,person_map=np.fliplr(f.person_map),face_map=np.fliplr(f.face_map),
                               face_boxes=((.35,.2,.52,.5),),scene_cut=f.timestamp==3.)
                       if f.timestamp >= 3. else f)
    result=PlacementPlanner(video,layout,production=True,subject_reading_zone=True).plan(plans,flipped,sizes)
    assert len(result)==len(plans)
    # Local evidence can release the old pocket before a detected cut if the
    # next face already enters its visible interval. No face may be covered.
    assert all(p.placement.name in ('FACE_LEFT','middle-left','bottom-center') for p in result[:3])
    assert len({p.placement.name for p in result[3:]})==1
    assert result[3].scene_cut and result[3].change_reason in (
        'scene-cut','stable-reading-zone','face-facing-reading-zone')


def test_detected_head_direction_prefers_screen_facing_side():
    from magic_hour_subtitles.core.models import FaceDirectionEvidence
    video,layout,frames,plans,sizes=fixture()
    empty=np.zeros_like(frames[0].person_map)
    planner=PlacementPlanner(video,layout,production=True,subject_reading_zone=True)
    for facing,expected in [('left','FACE_LEFT'),('right','FACE_RIGHT')]:
        evidence=[replace(f,person_map=empty,face_map=empty,
                          face_directions=(FaceDirectionEvidence((.40,.2,.60,.4),facing,.95),))
                  for f in frames]
        result=planner.plan(plans,evidence,[(180,80)]*len(plans))
        assert all(p.placement.name==expected for p in result)
        assert result==planner.plan(plans,evidence,[(180,80)]*len(plans))


def test_portrait_can_use_a_measured_face_aside_when_it_fits():
    from magic_hour_subtitles.core.models import FaceDirectionEvidence
    video,layout,frames,plans,sizes=fixture()
    video=replace(video,width=600,height=1000)
    evidence=[replace(f,person_map=np.zeros_like(f.person_map),face_boxes=((.55,.2,.75,.4),),
                      face_directions=(FaceDirectionEvidence((.55,.2,.75,.4),'left',.95),)) for f in frames]
    result=PlacementPlanner(video,layout,production=True,subject_reading_zone=True).plan(
        plans,evidence,[(150,80)]*len(plans))
    assert all(p.placement.name=='FACE_LEFT' for p in result)
    assert all(p.placement.x>=layout.margin_x and p.placement.x+p.placement.width<=video.width-layout.margin_x for p in result)


def test_fractional_face_boundary_does_not_reject_the_facing_pocket():
    from magic_hour_subtitles.core.models import FaceDirectionEvidence
    video,layout,frames,_,_=fixture()
    box=(.4034,.2,.6034,.4)
    evidence=[replace(f,face_directions=(FaceDirectionEvidence(box,'right',.95),)) for f in frames]
    candidates=PlacementPlanner(video,layout,production=True,subject_reading_zone=True)._subject_candidates((180,80),evidence)
    assert [p.name for p in candidates]==['FACE_RIGHT']
    assert candidates[0].x >= box[2]*video.width+min(video.width,video.height)*.025


def test_authored_vocabulary_and_measured_portrait_fallback_still_win():
    video,layout,frames,plans,sizes=fixture()
    result=PlacementPlanner(video,layout,production=True,subject_reading_zone=True,
                            allowed_placements=('bottom-center',)).plan(plans,frames,sizes)
    assert all(p.placement.name=='bottom-center' for p in result)
    portrait=replace(video,width=600,height=1000)
    planner=PlacementPlanner(portrait,layout,production=True,subject_reading_zone=True)
    assert planner._subject_candidates((230,100),frames)==[]
    assert all(p.placement.name in ('middle-center','bottom-center')
               for p in planner.plan(plans,frames,[(230,100)]*len(plans)))


def test_safe_reading_zone_is_not_released_just_for_a_cut():
    video,layout,frames,plans,sizes=fixture()
    empty=np.zeros_like(frames[0].person_map)
    frames=[replace(f,person_map=empty,face_map=empty,face_boxes=(),scene_cut=f.timestamp==3.) for f in frames]
    result=PlacementPlanner(video,layout,production=True,subject_reading_zone=True).plan(plans,frames,[(230,100)]*6)
    assert len({p.placement.name for p in result})==1
    assert result[3].scene_cut and result[3].anchor_retained


def test_large_display_fallback_cannot_dilute_detected_face_safety():
    video,layout,frames,plans,_ = fixture()
    # Coarse occupancy evidence is deliberately blank: known face boxes still
    # prevent the enlarged conventional middle candidate crossing the face.
    frames = [replace(f,person_map=np.zeros_like(f.person_map)) for f in frames]
    sizes = [(650,100)] * len(plans)
    result = PlacementPlanner(video,layout,production=True,subject_reading_zone=True).plan(plans,frames,sizes)
    pad = min(video.width,video.height)*.025
    for item in result:
        p=item.placement
        assert not any(p.x < b[2]*video.width+pad and p.x+p.width > b[0]*video.width-pad
                       and p.y < b[3]*video.height+pad and p.y+p.height > b[1]*video.height-pad
                       for f in frames for b in f.face_boxes)


def test_safe_face_side_survives_orientation_flicker_until_cut():
    from magic_hour_subtitles.core.models import FaceDirectionEvidence
    video,layout,frames,plans,_=fixture()
    empty=np.zeros_like(frames[0].person_map)
    evidence=[replace(f,person_map=empty,face_map=empty,face_boxes=((.4,.2,.6,.4),),
        face_directions=(FaceDirectionEvidence((.4,.2,.6,.4),'left' if i<2 else 'right',.95),),
        scene_cut=i==4) for i,f in enumerate(frames)]
    planner=PlacementPlanner(video,layout,production=True,subject_reading_zone=True)
    result=planner.plan(plans,evidence,[(180,80)]*len(plans))
    assert all(p.placement.name=='FACE_LEFT' for p in result[:4])
    assert all(p.placement.name=='FACE_RIGHT' for p in result[4:])
    assert result==planner.plan(plans,evidence,[(180,80)]*len(plans))


def test_changed_subject_position_releases_side_without_cut_detection():
    from magic_hour_subtitles.core.models import FaceDirectionEvidence
    video,layout,frames,plans,_=fixture()
    empty=np.zeros_like(frames[0].person_map)
    evidence=[]
    for i,f in enumerate(frames):
        box=(.3,.2,.5,.4) if i<3 else (.5,.2,.7,.4)
        evidence.append(replace(f,person_map=empty,face_map=empty,face_boxes=(box,),
            face_directions=(FaceDirectionEvidence(box,'right' if i<3 else 'left',.95),),scene_cut=False))
    result=PlacementPlanner(video,layout,production=True,subject_reading_zone=True).plan(
        plans,evidence,[(180,80)]*len(plans))
    assert result[0].placement.name=='FACE_RIGHT'
    assert result[-1].placement.name=='FACE_LEFT'
