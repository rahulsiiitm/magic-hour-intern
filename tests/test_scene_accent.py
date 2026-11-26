"""Deterministic per-shot accent (palette.scene_accent) on synthetic frames."""
import colorsys

import numpy as np

from magic_hour_subtitles.core.models import Caption, Word, ResolvedWordStyle, ResolvedCaptionLine, FrameAnalysis, FaceDirectionEvidence
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.palette.scene_accent import (
    apply_scene_accents, resolve_shot_accent, shots_from_analyses)
from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG

GOLD = '#E5C378'


def frame(rgb, size=(90, 160)):
    return np.full((*size, 3), rgb, dtype=np.uint8)


def hue_of(color):
    rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return colorsys.rgb_to_hls(*rgb)[0] * 360


def test_red_scene_gives_red_accent():
    accent, reason = resolve_shot_accent([frame((200, 20, 25))] * 3, GOLD)
    assert reason['source'] == 'scene' and reason['hue_name'] == 'red'
    assert accent != GOLD and (hue_of(accent) < 15 or hue_of(accent) > 345)
    assert reason['contrast'] >= 1.5 and reason['shadow_contrast'] >= 3


def test_dark_letterboxed_red_still_counts():
    # Graded film: a dark saturated red suit filling 10% of a letterboxed picture.
    shot = frame((12, 12, 12))
    shot[:20], shot[-20:] = 0, 0
    shot[30:40, :] = (48, 6, 8)
    accent, reason = resolve_shot_accent([shot] * 3, GOLD)
    assert reason['source'] == 'scene' and reason['hue_name'] == 'red'
    # Dark noise without real chroma never counts.
    noisy = frame((12, 12, 12))
    noisy[::2, ::2] = (28, 10, 10)
    assert resolve_shot_accent([noisy] * 3, GOLD)[0] == GOLD


def test_blue_sky_gives_blue_accent():
    accent, reason = resolve_shot_accent([frame((40, 110, 230))] * 3, GOLD)
    assert reason['source'] == 'scene' and 200 < hue_of(accent) < 235


def test_grey_scenes_fall_back_to_gold():
    for rgb in ((128, 128, 128), (10, 10, 10), (245, 245, 245)):
        accent, reason = resolve_shot_accent([frame(rgb)] * 3, GOLD)
        assert (accent, reason['source']) == (GOLD, 'fallback'), rgb


def test_skin_never_tints_the_accent_but_warm_scenery_does():
    # Skin is judged only where a person is. A face filling the shot (its
    # person mask) keeps gold; the same warm tone with nobody there (a beige
    # wall, anime lamplight) is a color. Kaiju No. 8 ending: the old global
    # skin rule removed 30-46% of warm anime frames.
    for rgb in ((224, 172, 140), (190, 130, 100)):
        person = [np.ones((90, 160), bool)] * 3
        assert resolve_shot_accent([frame(rgb)] * 3, GOLD, person)[0] == GOLD, rgb
        accent, reason = resolve_shot_accent([frame(rgb)] * 3, GOLD)
        assert reason['source'] == 'scene' and 10 < hue_of(accent) < 40, rgb


def test_small_vivid_object_does_not_win():
    grey = frame((120, 120, 120))
    grey[:10, :10] = (220, 20, 20)
    accent, reason = resolve_shot_accent([grey] * 3, GOLD)
    assert accent == GOLD and reason["area_share"] < .08


def test_accent_stable_within_shot_and_changes_only_at_cut():
    words = [Word(t, i * .5, i * .5 + .4) for i, t in enumerate("one two three four five six".split())]
    plans = analyze_captions([Caption(words[0:2]), Caption(words[2:4]), Caption(words[4:6])])
    styled = []
    from dataclasses import replace
    for p in plans:
        roles = (ResolvedWordStyle('f', 1.4, GOLD), ResolvedWordStyle('f', 1., '#FFFFFF'))
        styled.append(replace(p, resolved_word_styles=roles,
                              resolved_lines=(ResolvedCaptionLine(0, 2, 'f', 'f', 1., 1.4, '#FFFFFF', GOLD, 'center'),)))
    cut = FrameAnalysis(1.95, 0, 1, 1, None, None, None, scene_cut=True)
    shots = shots_from_analyses([cut], 3.)
    assert shots == [(0., 1.95), (1.95, 3.)]
    red, grey = [frame((200, 20, 25))] * 3, [frame((128, 128, 128))] * 3
    result, records = apply_scene_accents(styled, shots, [red, grey], GOLD)
    colors = [p.resolved_word_styles[0].color for p in result]
    assert colors[0] == colors[1] != GOLD and colors[2] == GOLD
    assert [p.resolved_lines[0].keyword_color for p in result] == colors
    # Body text never changes; records carry the reason for every block.
    assert all(p.resolved_word_styles[1].color == '#FFFFFF' for p in result)
    assert [r['shot'] for r in records] == [0, 0, 1] and records[2]['source'] == 'fallback'
    assert apply_scene_accents(styled, shots, [red, grey], GOLD) == (result, records)


def accented_blocks(count):
    from dataclasses import replace
    words = [Word(f"w{i}", float(i), i + .8) for i in range(count * 2)]
    plans = analyze_captions([Caption(words[i:i + 2]) for i in range(0, count * 2, 2)])
    roles = (ResolvedWordStyle('f', 1.4, GOLD), ResolvedWordStyle('f', 1., '#FFFFFF'))
    return [replace(p, resolved_word_styles=roles,
                    resolved_lines=(ResolvedCaptionLine(0, 2, 'f', 'f', 1., 1.4, '#FFFFFF', GOLD, 'center'),))
            for p in plans]


def green_with_orange():
    image = frame((30, 170, 40)).copy()
    image[:, :20] = (235, 120, 20)
    return image


def two_second_shots(count):
    return [(float(i * 2), float(i * 2 + 2)) for i in range(count)]


def test_repeated_shot_hue_takes_the_shots_next_hue():
    green = [frame((30, 170, 40))] * 3
    varied = [green_with_orange()] * 3
    # The words sit on green, so the orange stands out and is chosen outright.
    result, records = apply_scene_accents(accented_blocks(3), two_second_shots(2) + [(4., 6.)],
                                          [green, varied, green], GOLD, vary_repeats=True)
    assert [r['source'] for r in records] == ['scene', 'scene', 'scene']
    # On a colorless caption band green leads again and repeats: variety takes the orange.
    neutral = green_with_orange().copy()
    neutral[40:77, 32:128] = (110, 110, 110)
    _, by_variety = apply_scene_accents(accented_blocks(2), two_second_shots(2), [green, [neutral] * 3], GOLD,
                                        vary_repeats=True)
    assert [r['source'] for r in by_variety] == ['scene', 'variety'] and 15 < hue_of(by_variety[1]['accent']) < 45
    first, second, third = (hue_of(r['accent']) for r in records)
    assert 90 < first < 150 and 15 < second < 45 and 90 < third < 150
    assert result[1].resolved_word_styles[0].color == records[1]['accent']
    assert result[1].resolved_lines[0].keyword_color == records[1]['accent']


def test_repeated_hue_with_no_other_color_falls_back_to_gold():
    green = [frame((30, 170, 40))] * 3
    _, records = apply_scene_accents(accented_blocks(2), two_second_shots(2), [green, green], GOLD, vary_repeats=True)
    assert records[0]['source'] == 'scene'
    assert records[1]['source'] == 'fallback' and records[1]['accent'] == GOLD


def test_gold_blocks_do_not_reset_the_repeat_check():
    green, grey = [frame((30, 170, 40))] * 3, [frame((128, 128, 128))] * 3
    _, records = apply_scene_accents(accented_blocks(3), two_second_shots(2) + [(4., 6.)],
                                     [green, grey, green], GOLD, vary_repeats=True)
    assert [r['accent'] == GOLD for r in records] == [False, True, True]


def test_variety_is_off_by_default_and_only_sara_and_caret_use_it():
    green = [frame((30, 170, 40))] * 3
    _, records = apply_scene_accents(accented_blocks(2), two_second_shots(2), [green, green], GOLD)
    assert records[0]['accent'] == records[1]['accent'] != GOLD
    assert {k for k, v in TEMPLATE_CATALOG.items() if v.scene_accent_variety} == {'sara', 'caret'}


def test_which_templates_use_scene_accent_and_character_colors():
    used = {'sara', 'pastor', 'redline_kinetic', 'spotlight'}
    # Caret takes scene colours too, without character colours.
    assert {k for k, v in TEMPLATE_CATALOG.items() if v.scene_accent} == used | {'caret'}
    assert {k for k, v in TEMPLATE_CATALOG.items() if v.character_colors} == used
    # Pastor keeps its yellow and Redline its red as the fallback; Pastor
    # measures its top band.
    assert TEMPLATE_CATALOG['pastor'].preset.hero_color == '#F2E14C'
    assert TEMPLATE_CATALOG['redline_kinetic'].preset.hero_color == '#FD060A'
    assert TEMPLATE_CATALOG['redline_kinetic'].scene_accent_band is None
    assert TEMPLATE_CATALOG['sara'].scene_accent_band is None
    assert TEMPLATE_CATALOG['pastor'].scene_accent_band[1] < .1


def test_backdrop_band_decides_readability():
    # Red bottom half, near-white top: a red accent reads over the default
    # mid band but not over a top band.
    shot = frame((235, 235, 235))
    shot[45:] = (200, 20, 25)
    mid, reason = resolve_shot_accent([shot] * 3, GOLD)
    top, top_reason = resolve_shot_accent([shot] * 3, GOLD, band=(.1, .03, .9, .4))
    assert top_reason['backdrop_luma'] > reason['backdrop_luma']
    assert mid != GOLD and reason['source'] == 'scene'
    assert top == GOLD and top_reason['source'] == 'fallback'


def test_scene_accent_survives_creative_plan_replay(tmp_path):
    from dataclasses import replace
    from unittest.mock import patch
    from test_sara import fixture
    from magic_hour_subtitles._3_creative.style.template_adaptation import adapt_template_plans
    from magic_hour_subtitles._3_creative.planning.creative_plan_compiler import (
        compile_creative_plan, creative_plan_to_layout_input, finalize_creative_plan)
    from magic_hour_subtitles._3_creative.creative_plan_io import save_creative_plan, load_creative_plan
    from magic_hour_subtitles._3_creative.creative_plan_replay import build_states_from_creative_plan
    from magic_hour_subtitles._4_layout.layout import LayoutEngine, approve_execution_geometry
    template, video, style, layout, plans = fixture()
    ranked = [replace(p, primary_span=(4,), hero_score=20.) if i == 0 else p for i, p in enumerate(plans)]
    with patch('magic_hour_subtitles._3_creative.style.template_adaptation.resolve_phrase_prominence',
               return_value=ranked):
        adapted = adapt_template_plans(plans, template, style=style, layout=layout, video_info=video)
    adapted, _ = apply_scene_accents(adapted, [(0., video.duration)], [[frame((200, 20, 25))] * 3], GOLD)
    red = adapted[0].resolved_word_styles[4].color
    assert red != GOLD
    draft = compile_creative_plan(adapted, video, style=style, layout=layout, template=template,
                                  is_normal_mode=False, is_creative_engine=True)
    adapted, _, style = creative_plan_to_layout_input(draft, adapted, style)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    states, _ = approve_execution_geometry(engine.build_dynamic_states(adapted), adapted, video, style, layout)
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'identity')
    final = finalize_creative_plan(draft, states=states, plans=adapted, style=style, layout=layout,
                                   video_info=video, source_video=source, composition=template.composition)
    save_creative_plan(final, tmp_path / 'p.json')
    replayed = build_states_from_creative_plan(load_creative_plan(tmp_path / 'p.json'), video)
    assert replayed == list(final.approved_states)
    assert red in {w.resolved_color for s in replayed for w in s.rendered_words}
    assert GOLD not in {w.resolved_color for s in replayed for w in s.rendered_words}


def subject_shot(subject_rgb, background_rgb):
    """A centred subject covering a third of the frame, with its mask."""
    image, mask = frame(background_rgb), np.zeros((90, 160), bool)
    image[20:80, 50:110], mask[20:80, 50:110] = subject_rgb, True
    return [image] * 3, [mask] * 3


def test_subject_focused_shot_takes_the_subject_color():
    # Red costume in a big blue room: the subject wins over the dominant scene.
    frames, masks = subject_shot((200, 20, 25), (40, 110, 230))
    accent, reason = resolve_shot_accent(frames, GOLD, masks)
    assert reason['source'] == 'subject' and reason['subject_hue'] == 'red'
    # Green character in a dark room.
    frames, masks = subject_shot((60, 150, 50), (15, 15, 15))
    accent, reason = resolve_shot_accent(frames, GOLD, masks)
    assert reason['source'] == 'subject' and 90 < hue_of(accent) < 150
    # Without masks the same frames read as a generic scene.
    assert resolve_shot_accent(subject_shot((200, 20, 25), (40, 110, 230))[0], GOLD)[1]['source'] == 'scene'


def test_colorless_subject_uses_scene_then_gold():
    # Podcast host in a grey shirt before a teal wall: the wall's hue.
    frames, masks = subject_shot((90, 90, 90), (30, 160, 150))
    accent, reason = resolve_shot_accent(frames, GOLD, masks)
    assert reason['source'] == 'scene' and 'subject has no vivid hue' in reason['reason']
    # Grey shirt before a grey wall: Champagne Gold.
    frames, masks = subject_shot((90, 90, 90), (140, 140, 140))
    assert resolve_shot_accent(frames, GOLD, masks)[0] == GOLD


def test_decode_uses_analysed_frames_and_masks(tmp_path):
    import cv2
    from magic_hour_subtitles._3_creative.palette.scene_accent import decode_shot_frames
    path = tmp_path / 'clip.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (160, 90))
    for _ in range(20):
        writer.write(frame((25, 20, 200)))  # BGR red
    writer.release()
    person = np.zeros((9, 16), np.uint8)
    person[2:8, 5:11] = 255
    analyses = [FrameAnalysis(t, 0, 16, 9, person, None, None) for t in (.2, .5, .8, 1.1)]
    frames, masks, used = decode_shot_frames(path, [(0., 2.)], analyses)
    assert len(frames[0]) == len(masks[0]) == 3 and masks[0][0].shape == frames[0][0].shape[:2]
    assert [a.timestamp for a in used[0]] == [.2, .8, 1.1]
    accent, reason = resolve_shot_accent(frames[0], GOLD, masks[0])
    assert reason['source'] == 'subject' and reason['subject_hue'] == 'red'
    # A caption between the three shot samples gets its own nearby frame.
    _, _, nearby = decode_shot_frames(path, [(0., 2.)], analyses, block_times=[.5, .51])
    assert [a.timestamp for a in nearby[0]] == [.2, .5, .8, 1.1]




# Characters: two people, one speaking, measured on the speaker only.
def two_person_shot(left_rgb, right_rgb, speaking='right'):
    """Two people (left/right thirds); the speaker's lip region moves."""
    image = frame((30, 30, 30))
    image[20:90, 15:55], image[20:90, 105:145] = left_rgb, right_rgb
    person = np.zeros((9, 16), np.uint8)
    person[2:9, 1:6], person[2:9, 10:15] = 255, 255
    motion = np.zeros((9, 16), np.uint8)
    lips = (slice(3, 4), slice(2, 5)) if speaking == 'left' else (slice(3, 4), slice(11, 14))
    motion[lips] = 255
    faces = ((.1, .2, .35, .45), (.65, .2, .9, .45))
    analyses = [FrameAnalysis(t, 0, 16, 9, person, None, motion, face_boxes=faces,
                              face_directions=tuple(FaceDirectionEvidence(box, 'front', .95) for box in faces)) for t in (.2, .5, .8)]
    return [image] * 3, analyses


def voiced_plans(spec):
    """Plans whose words carry speaker ids: spec = [(speaker, start)]."""
    from dataclasses import replace
    captions = [Caption([Word('hello', s, s + .4, speaker_id=v), Word('there', s + .5, s + .9, speaker_id=v)])
                for v, s in spec]
    roles = (ResolvedWordStyle('f', 1.4, GOLD), ResolvedWordStyle('f', 1., '#FFFFFF'))
    return [replace(p, resolved_word_styles=roles,
                    resolved_lines=(ResolvedCaptionLine(0, 2, 'f', 'f', 1., 1.4, '#FFFFFF', GOLD, 'center'),))
            for p in analyze_captions(captions)]


class FakeClip:
    """Deterministic stand-in for ClipCharacterModel: a crop's look is its
    mean color, and its color family is named by ``family_of``."""

    def __init__(self, family_of, skin_of=lambda e: 'none'):
        self.family_of, self.skin_of = family_of, skin_of

    def embed(self, crops):
        # The shot's dark background (30, 30, 30) is not the person.
        pixels = [c.reshape(-1, 3) for c in crops]
        vectors = np.array([(p[np.abs(p.astype(int) - 30).sum(axis=1) > 6] if
                             (np.abs(p.astype(int) - 30).sum(axis=1) > 6).any() else p).mean(axis=0) + 1
                            for p in pixels])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def families(self, embeddings, skin=False):
        # Skin: 'none' is natural skin (every face by default).
        names = ['red', 'orange', 'yellow', 'green', 'teal', 'blue', 'purple', 'pink', 'none']
        rows = []
        for e in embeddings:
            row = np.full(9, .3 / 8)
            row[names.index((self.skin_of if skin else self.family_of)(e))] = .7
            rows.append(row)
        return np.array(rows)


def by_channel(e):
    """Red, green or blue family from the strongest channel; grey is none."""
    return 'none' if e.max() - e.min() < .15 else ('red', 'green', 'blue')[int(np.argmax(e))]


def characters_for(plans, shots, shot_frames, shot_analyses, clip):
    from magic_hour_subtitles._3_creative.palette.character_colors import resolve_block_characters
    crops = {a.timestamp: np.repeat(np.repeat(f, 3, 0), 3, 1)
             for frames, shot in zip(shot_frames, shot_analyses) for f, a in zip(frames, shot) if a is not None}
    return resolve_block_characters(plans, shots, shot_frames, shot_analyses, crops, clip)


def test_character_color_follows_the_speaking_person_and_their_voice():
    frames, analyses = two_person_shot((40, 110, 230), (200, 20, 25), speaking='right')
    grey = [frame((120, 120, 120))] * 3
    shots = [(0., 2.), (2., 3.)]
    plans = voiced_plans([('voice-1', 0.), ('voice-1', 1.), ('voice-1', 2.)])
    blocks, characters = characters_for(plans, shots, [frames, grey], [analyses, [None] * 3], FakeClip(by_channel))
    red = next(n for n, c in characters.items() if c['clip_family'] == 'red')
    assert characters[red]['source'] == 'character' and characters[red]['voices'] == ['voice-1']
    # The red speaker, not the blue listener; and still red in a grey shot without them.
    assert [b['character'] for b in blocks] == [red] * 3
    # Seen in only three frames the character is not established, so its voice decides.
    assert blocks[2]['how'] == 'voice-1 is ' + red
    result, records = apply_scene_accents(plans, shots, [frames, grey], GOLD, block_characters=blocks)
    assert all(hue_of(p.resolved_word_styles[0].color) < 15 or hue_of(p.resolved_word_styles[0].color) > 345
               for p in result)
    assert [r['source'] for r in records] == ['character'] * 3 and records[2]['character'] == red


def test_dull_character_takes_its_clip_family_and_grey_stays_gold():
    # Olive-lit green skin: too dull for pixels, named green by CLIP.
    frames, analyses = two_person_shot((40, 110, 230), (60, 66, 44), speaking='right')
    plans = voiced_plans([('voice-1', 0.)])
    blocks, characters = characters_for(plans, [(0., 1.)], [frames], [analyses],
                                        FakeClip(lambda e: 'green' if e[1] > e[2] + .1 else 'none'))
    assert blocks[0]['source'] == 'character_canonical' and abs(blocks[0]['hue'] * 360 - 120) < 1
    # A grey speaker has no color of their own and keeps the authored gold.
    frames, analyses = two_person_shot((200, 20, 25), (90, 90, 90), speaking='right')
    blocks, _ = characters_for(plans, [(0., 1.)], [frames], [analyses], FakeClip(by_channel))
    _, records = apply_scene_accents(plans, [(0., 1.)], [frames], GOLD, block_characters=blocks)
    assert blocks[0]['hue'] is None and records[0]['source'] == 'fallback'


def test_green_skinned_character_in_dark_clothes_is_green():
    # Founder 2026-10-31: Smart Hulk wears a dark sweater; only his face is
    # green. Faces read as green skin give him green, whatever he wears; a
    # character with natural skin keeps the clothing evidence.
    frames, analyses = two_person_shot((40, 110, 230), (35, 35, 40), speaking='right')
    plans = voiced_plans([('voice-1', 0.)])
    right_face = lambda e: 'green' if e.max() - e.min() < .15 else 'none'   # the speaker's dark face
    blocks, characters = characters_for(plans, [(0., 1.)], [frames], [analyses],
                                        FakeClip(by_channel, skin_of=right_face))
    assert blocks[0]['source'] == 'character_skin' and abs(blocks[0]['hue'] * 360 - 120) < 1
    speaker = characters[blocks[0]['character']]
    assert speaker['skin_family'] == 'green' and speaker['skin_faces'] == 3
    # Natural faces: no skin color, so the same dark speaker has no color.
    blocks, _ = characters_for(plans, [(0., 1.)], [frames], [analyses], FakeClip(by_channel))
    assert blocks[0]['hue'] is None


def test_skin_needs_an_unnatural_family_over_most_faces():
    from magic_hour_subtitles._3_creative.palette.character_colors import _skin_family
    green = np.full((4, 9), .02)
    green[:, 3] = .84
    assert _skin_family(green)[0] == 'green'
    assert _skin_family(green[:2])[0] is None                  # too few faces
    warm = np.roll(green, -2, axis=1)                         # orange: faces in warm light
    assert _skin_family(warm)[0] is None
    mixed = green.copy()
    mixed[2:, 3], mixed[2:, 8] = .02, .84                       # half natural
    assert _skin_family(mixed)[0] is None
    # Cold-graded shots of one green face read teal: unnatural families pool,
    # and the leading one names the color.
    graded = green.copy()
    graded[1, 3], graded[1, 4] = .3, .54
    assert _skin_family(graded)[0] == 'green'


def test_repeated_dull_character_family_survives_moderate_confidence():
    from magic_hour_subtitles._3_creative.palette.character_colors import _character_color

    people = [dict(shot=i // 2, frame=i, counts=np.zeros(12), sin=np.zeros(12),
                   cos=np.zeros(12), pixels=100, hues=np.array([])) for i in range(6)]
    # Green family, strong lead, but below the ordinary .45 cutoff.
    scores = np.full((6, 9), .061)
    scores[:, 3] = .424
    scores[:, 8] = .149
    candidates, _ = _character_color(people, scores)
    assert candidates[0][:2] == (120., 'character_canonical')
    # Repeated samples from one shot cannot relax the confidence gate.
    assert not _character_color([dict(p, shot=0) for p in people], scores)[0]
    # Repeated shots cannot rescue a weak family lead or conflicting pixels.
    scores[:, 8] = .25
    assert not _character_color(people, scores)[0]
    scores[:, 8] = .149
    conflicting = [dict(p, counts=np.ones(12)) for p in people]
    assert not _character_color(conflicting, scores)[0]


def test_block_without_character_uses_its_shot():
    plans = voiced_plans([(None, 0.)])
    blue_sky = [frame((40, 110, 230))] * 3
    blocks, characters = characters_for(plans, [(0., 1.)], [blue_sky], [[None] * 3], FakeClip(by_channel))
    assert blocks == [None] and characters == {}
    _, records = apply_scene_accents(plans, [(0., 1.)], [blue_sky], GOLD, block_characters=blocks)
    assert records[0]['source'] == 'scene' and records[0]['character'] is None


def test_two_people_in_one_frame_are_never_one_character():
    # Look-alike crops (same color): without the rule they would cluster together.
    frames, analyses = two_person_shot((200, 20, 25), (205, 22, 27), speaking='right')
    plans = voiced_plans([('voice-1', 0.)])
    _, characters = characters_for(plans, [(0., 1.)], [frames], [analyses], FakeClip(by_channel))
    assert len(characters) == 2 and all(c['appearances'] == 3 for c in characters.values())


def test_line_over_another_characters_shot_claims_no_color():
    from dataclasses import replace
    red_frames, red_analyses = two_person_shot((90, 90, 90), (200, 20, 25), speaking='right')
    blue_frames, blue_analyses = two_person_shot((90, 90, 90), (40, 110, 230), speaking='right')
    shift = lambda analyses, dt: [replace(a, timestamp=a.timestamp + dt) for a in analyses]
    shots = [(0., 1.), (1., 2.), (2., 3.), (3., 4.)]
    frames = [red_frames, blue_frames, red_frames, blue_frames]
    analyses = [red_analyses, shift(blue_analyses, 1), shift(red_analyses, 2), shift(blue_analyses, 3)]
    # voice-1 is heard over both looks equally: who speaks it is unclear.
    plans = voiced_plans([('voice-1', 0.), ('voice-1', 1.), ('voice-2', 2.), ('voice-2', 3.)])
    import magic_hour_subtitles._3_creative.palette.character_colors as cc
    original = cc.CHARACTER_MIN_APPEARANCES
    cc.CHARACTER_MIN_APPEARANCES = 2
    try:
        blocks, _ = characters_for(plans, shots, frames, analyses, FakeClip(by_channel))
    finally:
        cc.CHARACTER_MIN_APPEARANCES = original
    assert all(b['character'] is None and b['reason'] == 'speaker ambiguous' for b in blocks)
    _, records = apply_scene_accents(plans, shots, frames, GOLD, block_characters=blocks)
    assert {r['source'] for r in records} == {'fallback'} and {r['accent'] for r in records} == {GOLD}


def test_clip_weights_are_never_downloaded():
    import pytest
    from magic_hour_subtitles._3_creative.palette.character_colors import ClipCharacterModel
    # local_files_only: a model missing from the cache fails fast (OSError,
    # which the pipeline turns into shot colors) instead of downloading.
    with pytest.raises(OSError):
        ClipCharacterModel('openai/not-a-cached-clip-model').embed([np.zeros((8, 8, 3), np.uint8)])


def test_render_falls_back_to_shot_colors_without_clip(monkeypatch, tmp_path):
    import types
    import warnings
    import magic_hour_subtitles._3_creative.palette.character_colors as cc
    from magic_hour_subtitles.pipeline import _resolve_block_characters

    def offline(self, crops):
        raise OSError("CLIP weights not in the local cache")
    monkeypatch.setattr(cc.ClipCharacterModel, 'embed', offline)
    frames, analyses = two_person_shot((40, 110, 230), (200, 20, 25))
    monkeypatch.setattr(cc, 'decode_crop_frames', lambda path, ts: {a.timestamp: f for a, f in zip(analyses, frames)})
    run = types.SimpleNamespace(input_path=tmp_path / 'v.mp4', analyses=analyses, creative_diagnostics={})
    plans = voiced_plans([('voice-1', 0.)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        blocks = _resolve_block_characters(run, plans, [(0., 1.)], [frames], [analyses])
    assert blocks == [None] and run.creative_diagnostics['characters']['status'] == 'unavailable'
    assert any('Character colors unavailable' in str(w.message) for w in caught)


def test_two_regions_without_faces_may_be_one_person():
    from dataclasses import replace
    # Two hands of one presenter (no faces): separate regions, same look.
    frames, analyses = two_person_shot((200, 20, 25), (205, 22, 27), speaking='right')
    analyses = [replace(a, face_boxes=(), face_directions=()) for a in analyses]
    plans = voiced_plans([('voice-1', 0.)])
    _, characters = characters_for(plans, [(0., 1.)], [frames], [analyses], FakeClip(by_channel))
    assert len(characters) == 1


def test_speaker_votes_count_characters_across_frames(monkeypatch):
    from dataclasses import replace
    import magic_hour_subtitles._3_creative.palette.character_colors as cc
    images, analyses = two_person_shot((40, 110, 230), (200, 20, 25))
    analyses = [replace(a, timestamp=t) for a, t in zip(analyses, (.2, .5, .8))]
    # First frame votes blue; the next two vote red. Detection ids are distinct.
    components = iter([1, 2, 2])
    monkeypatch.setattr(cc, 'speaking_component', lambda *args: (next(components), 'test'))
    places = {(0, 0, 1): 0, (0, 1, 2): 1, (0, 2, 2): 2}
    result = cc._speaking_people(voiced_plans([(None, 0.)]), [(0., 1.)], [images], [analyses],
                                 places, {0: 0, 1: 1, 2: 1})
    assert result == [1]


def test_speaker_vote_tie_does_not_claim_a_character(monkeypatch):
    import magic_hour_subtitles._3_creative.palette.character_colors as cc
    images, analyses = two_person_shot((40, 110, 230), (200, 20, 25))
    components = iter([1, 2])
    monkeypatch.setattr(cc, 'speaking_component', lambda *args: (next(components), 'test'))
    places = {(0, 0, 1): 0, (0, 1, 2): 1}
    assert cc._speaking_people(voiced_plans([(None, 0.)]), [(0., 1.)], [images[:2]],
                               [analyses[:2]], places, {0: 0, 1: 1}) == [None]


def test_distant_frame_cannot_identify_a_blocks_speaker():
    from dataclasses import replace
    import magic_hour_subtitles._3_creative.palette.character_colors as cc
    images, analyses = two_person_shot((40, 110, 230), (200, 20, 25))
    analyses = [replace(a, timestamp=a.timestamp + 8) for a in analyses]
    places = {(0, i, component): i * 2 + component for i in range(3) for component in (1, 2)}
    identities = {value: value % 2 for value in places.values()}
    assert cc._speaking_people(voiced_plans([(None, 0.)]), [(0., 10.)], [images], [analyses],
                               places, identities) == [None]


def test_only_nearby_shot_is_used_for_a_block():
    from magic_hour_subtitles._3_creative.palette.scene_accent import _block_shot
    assert _block_shot(voiced_plans([(None, 4.)])[0], [(0., 1.), (6., 7.)]) is None


def test_speaker_face_coordinates_come_from_the_current_frame():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.palette.character_colors import speaking_component
    _, analyses = two_person_shot((40, 110, 230), (200, 20, 25), speaking='left')
    current = replace(analyses[-1], face_boxes=(analyses[-1].face_boxes[1],),
                      face_directions=(analyses[-1].face_directions[1],),
                      motion_map=np.zeros_like(analyses[-1].motion_map))
    component, _ = speaking_component(current, (90, 160))
    assert component == 2


def test_protective_head_fallbacks_do_not_split_one_person():
    from dataclasses import replace
    # Occupancy protects both hands as possible heads; neither is a detected face.
    images, analyses = two_person_shot((200, 20, 25), (205, 22, 27))
    analyses = [replace(a, face_directions=()) for a in analyses]
    _, characters = characters_for(voiced_plans([('voice-1', 0.)]), [(0., 1.)],
                                    [images], [analyses], FakeClip(by_channel))
    assert len(characters) == 1
    assert next(iter(characters.values()))['appearances'] == 3


def test_two_faces_on_the_same_side_need_individual_motion_evidence():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.palette.character_colors import speaking_component
    people = np.zeros((90, 160), np.uint8)
    people[10:80, 8:25] = 255
    people[10:80, 30:65] = 255
    boxes = ((.05, .1, .15, .3), (.2, .1, .4, .3))
    analysis = FrameAnalysis(.5, 0, 160, 90, people, None, np.zeros_like(people), face_boxes=boxes,
                            face_directions=tuple(FaceDirectionEvidence(b, 'front', .95) for b in boxes))
    assert speaking_component(analysis, (90, 160))[0] is None
    motion = np.zeros_like(people)
    motion[22:27, 36:57] = 255
    speaking = replace(analysis, motion_map=motion)
    assert speaking_component(speaking, (90, 160))[0] == 2


def test_mixed_or_mostly_unknown_block_does_not_claim_one_voice():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.palette.character_colors import block_speaker
    plan = voiced_plans([('voice-1', 0.)])[0]
    for labels in [('voice-1', 'voice-2'), ('voice-1', None), (None, None)]:
        caption = Caption([replace(w, speaker_id=v) for w, v in zip(plan.caption.words, labels)])
        assert block_speaker(replace(plan, caption=caption)) is None
    assert block_speaker(plan) == 'voice-1'


def test_nodding_listener_does_not_beat_local_mouth_motion():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.palette.character_colors import speaking_component
    images, analyses = two_person_shot((40, 110, 230), (200, 20, 25))
    # Work at a finer map so mouth-only motion can be separated from a head nod.
    import cv2
    person = cv2.resize(analyses[0].person_map, (160, 90), interpolation=cv2.INTER_NEAREST)
    motion = np.zeros((90, 160), np.uint8)
    motion[18:41, 16:56] = 255  # left listener's entire face moves
    motion[33:40, 112:137] = 180  # right speaker's mouth moves
    current = replace(analyses[0], person_map=person, motion_map=motion,
                      map_width=160, map_height=90)
    assert speaking_component(current, (90, 160))[0] == 2


def test_shared_camera_motion_does_not_identify_a_speaker():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.palette.character_colors import speaking_component
    _, analyses = two_person_shot((40, 110, 230), (200, 20, 25))
    current = replace(analyses[0], motion_map=np.full_like(analyses[0].motion_map, 180))
    assert speaking_component(current, (90, 160))[0] is None


def test_without_shot_colors_only_a_character_recolors():
    # Redline revision 9: an accent is the speaker's color or the authored one, never the shot's.
    orange, grey = [frame((235, 120, 20))] * 3, [frame((128, 128, 128))] * 3
    hulk = dict(hue=125 / 360, source="character", character="character-1", how="face", reason="green skin")
    result, records = apply_scene_accents(accented_blocks(2), two_second_shots(2), [orange, grey], GOLD,
                                          block_characters=[None, hulk], shot_colors=False)
    assert records[0]['source'] == 'fallback' and records[0]['accent'] == GOLD
    assert records[1]['source'] == 'character' and 90 < hue_of(records[1]['accent']) < 150
    assert result[1].resolved_word_styles[0].color == records[1]['accent']
    # Shot colors on (Sara, Pastor): the same orange shot recolors the first block.
    _, sara = apply_scene_accents(accented_blocks(2), two_second_shots(2), [orange, grey], GOLD)
    assert sara[0]['source'] == 'scene'


def test_redline_takes_character_colors_only():
    from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG
    assert not TEMPLATE_CATALOG["redline_kinetic"].scene_accent_shot_colors
    assert all(TEMPLATE_CATALOG[t].scene_accent_shot_colors for t in ("sara", "pastor"))


# Kaiju No. 8 ending ("Nobody"), 2026-11-20: 36 of 40 Sara blocks kept the
# authored gold. The tests below pin the background-first order.
def violet_room_with_yellow_lamp():
    """A vivid violet room, a mid-grey floor behind the captions, a yellow lamp (10%)."""
    image = frame((150, 60, 230)).copy()
    image[40:77, 32:128] = (170, 170, 170)
    image[:25, :60] = (240, 220, 40)
    return image


def test_unreadable_dominant_hue_takes_the_backgrounds_next_readable_hue():
    # The opening of the Kaiju No. 8 ending: violet cannot be made clearly
    # lighter than the floor behind the words; the room's yellow can.
    accent, reason = resolve_shot_accent([violet_room_with_yellow_lamp()] * 3, GOLD)
    assert reason['source'] == 'scene' and reason['candidates'][0]['hue_name'] == 'violet'
    assert 40 < hue_of(accent) < 70, accent
    # Without another hue, a pale tone of the room's own violet comes before gold.
    plain = frame((150, 60, 230)).copy()
    plain[40:77, 32:128] = (170, 170, 170)
    accent, reason = resolve_shot_accent([plain] * 3, GOLD)
    assert reason['source'] == 'scene' and 250 < hue_of(accent) < 300


def test_character_without_a_color_takes_the_background_not_the_other_person():
    # A grey speaker beside a red listener over a blue backdrop: the words go
    # blue (the background), never red (the listener's color).
    shot = frame((40, 110, 230)).copy()
    shot[20:90, 15:55], shot[20:90, 105:145] = (200, 20, 25), (90, 90, 90)
    people = np.zeros(shot.shape[:2], bool)
    people[20:90, 15:55] = people[20:90, 105:145] = True
    grey = dict(hue=None, source="character", character="character-1", how="face", reason="no confident color")
    _, records = apply_scene_accents(accented_blocks(1), [(0., 2.)], [[shot] * 3], GOLD,
                                     shot_masks=[[people] * 3], block_characters=[grey])
    assert records[0]['source'] == 'background' and 190 < hue_of(records[0]['accent']) < 250
    # Without person masks the background cannot be told from the listener: gold.
    _, records = apply_scene_accents(accented_blocks(1), [(0., 2.)], [[shot] * 3], GOLD,
                                     block_characters=[grey])
    assert records[0]['source'] == 'fallback' and hue_of(records[0]['accent']) < 60


def test_repeat_keeps_the_shot_color_when_gold_is_the_same_color_family():
    orange = [frame((235, 120, 20))] * 3
    _, records = apply_scene_accents(accented_blocks(2), two_second_shots(2), [orange, orange], GOLD,
                                     vary_repeats=True)
    assert records[0]['source'] == 'scene'
    assert records[1]['accent'] == records[0]['accent'] and records[1]['source'] == 'scene'


def test_fallback_gold_is_lightened_until_readable():
    from magic_hour_subtitles._3_creative.palette.scene_accent import (
        MIN_BACKDROP_CONTRAST, _backdrop_luma, _contrast)
    beige = [frame((185, 175, 155))] * 3  # grey-beige, no hue (16% saturation); gold reads at about 1.4:1
    result, records = apply_scene_accents(accented_blocks(1), [(0., 2.)], [beige], GOLD)
    accent = records[0]['accent']
    assert records[0]['source'] == 'fallback' and accent != GOLD
    assert abs(hue_of(accent) - hue_of(GOLD)) < 4
    assert _contrast(accent, _backdrop_luma(beige)) >= MIN_BACKDROP_CONTRAST
    assert result[0].resolved_word_styles[0].color == accent


def test_pale_watercolor_sky_still_names_its_hue():
    # Anime skies are soft (about 33% saturation): the hue is clear even
    # though the pixels are not vivid; the accent is rebuilt as a vivid tone.
    accent, reason = resolve_shot_accent([frame((150, 185, 225))] * 3, GOLD)
    assert reason['source'] == 'scene' and 200 < hue_of(accent) < 235


def test_a_color_that_stands_out_beats_the_backdrops_own_color():
    # Words over a green field: the field's green cannot stand out from it,
    # the red flowers (5% of the picture) can.
    field = frame((60, 140, 60)).copy()
    field[:12, :60] = (210, 30, 40)
    accent, reason = resolve_shot_accent([field] * 3, GOLD)
    assert reason['source'] == 'scene' and (hue_of(accent) < 15 or hue_of(accent) > 345), reason
    # With no other color the field's own green is still used.
    accent, reason = resolve_shot_accent([frame((60, 140, 60))] * 3, GOLD)
    assert reason['source'] == 'scene' and 90 < hue_of(accent) < 150


def _state_over(gray, color, start=0., end=1.):
    """One caption state whose accent word sits on a uniform gray region, with its evidence."""
    from magic_hour_subtitles.core.models import RenderedWord, SubtitleState, VideoInfo
    word = RenderedWord('word', 100, 100, resolved_color=color)
    body = RenderedWord('body', 300, 100, resolved_color='#FFFFFF')
    state = SubtitleState(rendered_words=[word, body], start=start, end=end)
    frame_gray = np.full((90, 160), gray, np.uint8)
    analysis = FrameAnalysis(start, 0, 160, 90, None, None, None, gray_map=frame_gray)
    return state, [(80, 80, 200, 130), (280, 80, 400, 130)], analysis, VideoInfo(width=640, height=360, fps=24., duration=1.)


def test_final_accent_is_readable_where_the_words_actually_sit():
    from magic_hour_subtitles._3_creative.palette.scene_accent import (
        MIN_BACKDROP_CONTRAST, _contrast, finalize_accents_at_text)
    from magic_hour_subtitles._3_creative.style.readability import relative_luma
    blue = dict(hue=215., source='scene', reason='sky')
    # Gold was the fallback over the bright band, but the words sit on a
    # dark window: the shot's blue reads there and replaces it.
    state, boxes, analysis, video = _state_over(40, GOLD)
    record = dict(block=0, accent=GOLD, source='fallback', reason='band too bright', candidates=[blue])
    states, records = finalize_accents_at_text([state], [boxes], [analysis], video, [0], [record], GOLD)
    final = states[0].rendered_words[0].resolved_color
    assert records[0]['source'] == 'scene' and 200 < hue_of(final) < 235
    assert states[0].rendered_words[1].resolved_color == '#FFFFFF'
    # An orange accent landing on a white file window cannot be read there:
    # no candidate reads either, so the authored gold is lightened as far as it goes.
    orange = '#F3BC3F'
    state, boxes, analysis, video = _state_over(250, orange)
    record = dict(block=0, accent=orange, source='scene', reason='orange', candidates=[dict(hue=40., source='scene', reason='orange')])
    states, records = finalize_accents_at_text([state], [boxes], [analysis], video, [0], [record], GOLD)
    assert records[0]['final_check'] != 'kept'
    # A readable accent is kept as chosen.
    state, boxes, analysis, video = _state_over(30, orange)
    states, records = finalize_accents_at_text([state], [boxes], [analysis], video, [0], [dict(record)], GOLD)
    assert states[0].rendered_words[0].resolved_color == orange and records[0]['final_check'] == 'kept'


def test_a_speakers_color_is_paled_before_another_color_takes_the_line():
    # ASUS host (azure): over a mid-bright spot the vivid blue does not read,
    # but a paler blue does; it must win over the background's orange, so a
    # person keeps one color family (2026-11-20 comparison: one block went orange).
    from magic_hour_subtitles._3_creative.palette.scene_accent import finalize_accents_at_text
    host = dict(hue=210., source='character_pixels', reason='azure covers 41% of their pixels')
    wall = dict(hue=30., source='background', reason='orange covers 33% of the shot')
    state, boxes, analysis, video = _state_over(160, "#52AEF4")  # luma .35: vivid blue fails, vivid orange reads
    record = dict(block=0, accent='#52AEF4', source='character_pixels', reason='host', candidates=[host, wall])
    states, records = finalize_accents_at_text([state], [boxes], [analysis], video, [0], [record], GOLD)
    final = states[0].rendered_words[0].resolved_color
    assert records[0]['source'] == 'character_pixels' and 190 < hue_of(final) < 230, (final, records[0])


def test_character_colors_only_keeps_one_red_and_never_a_pale_tint():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.palette import scene_accent as module
    red = '#FD060A'
    blocks = [replace(p, resolved_word_styles=tuple(
        replace(w, color=red if w.color == GOLD else w.color) for w in p.resolved_word_styles))
        for p in accented_blocks(3)]
    def person(degrees):
        return dict(character='character-1', how='speaking on screen', reason='clothing',
                    hue=degrees / 360, source='character')
    people = [person(344.2), person(14.6), person(120.)]
    dark = frame((10, 10, 10))
    shots = two_second_shots(2) + [(4., 6.)]
    _, records = module.apply_scene_accents(blocks, shots, [[dark] * 3] * 3, red,
                                            block_characters=people, shot_colors=False)
    # Crimson and red-orange clothing keep the template red; green stays green.
    assert [r['accent'] for r in records[:2]] == [red, red]
    assert records[2]['accent'] != red and records[2]['source'] == 'character'
    # Where no vivid tone reads, the template red is used rather than a pale tint.
    for level in range(60, 256, 15):
        bright = frame((level, level, level))
        _, records = module.apply_scene_accents(blocks[:1], shots[:1], [[bright] * 3], red,
                                                block_characters=[person(220.)], shot_colors=False)
        if records[0]['accent'] != red:
            lightness = module.colorsys.rgb_to_hls(
                *(int(records[0]['accent'][i:i + 2], 16) / 255 for i in (1, 3, 5)))[1]
            assert lightness <= module.MAX_ACCENT_LIGHTNESS + .01
