"""Deterministic per-shot accent (palette.scene_accent) on synthetic frames."""
import colorsys

import numpy as np

from magic_hour_subtitles.core.models import Caption, Word, ResolvedWordStyle, ResolvedCaptionLine, FrameAnalysis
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


def test_grey_and_skin_scenes_fall_back_to_gold():
    for rgb in ((128, 128, 128), (10, 10, 10), (245, 245, 245), (224, 172, 140), (190, 130, 100)):
        accent, reason = resolve_shot_accent([frame(rgb)] * 3, GOLD)
        assert (accent, reason['source']) == (GOLD, 'fallback'), rgb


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


def test_only_sara_uses_scene_accent_and_character_colors():
    assert {k for k, v in TEMPLATE_CATALOG.items() if v.scene_accent} == {'sara'}
    assert {k for k, v in TEMPLATE_CATALOG.items() if v.character_colors} == {'sara'}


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
    analyses = [FrameAnalysis(t, 0, 16, 9, person, None, motion, face_boxes=faces) for t in (.2, .5, .8)]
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

    def __init__(self, family_of):
        self.family_of = family_of

    def embed(self, crops):
        # The shot's dark background (30, 30, 30) is not the person.
        pixels = [c.reshape(-1, 3) for c in crops]
        vectors = np.array([(p[np.abs(p.astype(int) - 30).sum(axis=1) > 6] if
                             (np.abs(p.astype(int) - 30).sum(axis=1) > 6).any() else p).mean(axis=0) + 1
                            for p in pixels])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def families(self, embeddings):
        names = ['red', 'orange', 'yellow', 'green', 'teal', 'blue', 'purple', 'pink', 'none']
        rows = []
        for e in embeddings:
            row = np.full(9, .3 / 8)
            row[names.index(self.family_of(e))] = .7
            rows.append(row)
        return np.array(rows)


def by_channel(e):
    """Red, green or blue family from the strongest channel; grey is none."""
    return 'none' if e.max() - e.min() < .15 else ('red', 'green', 'blue')[int(np.argmax(e))]


def characters_for(plans, shots, shot_frames, shot_analyses, clip):
    from magic_hour_subtitles._3_creative.palette.character_colors import resolve_block_characters
    analyses = [a for shot in shot_analyses for a in shot if a is not None]
    crops = {a.timestamp: np.repeat(np.repeat(f, 3, 0), 3, 1)
             for frames, shot in zip(shot_frames, shot_analyses) for f, a in zip(frames, shot) if a is not None}
    return resolve_block_characters(plans, shots, shot_frames, shot_analyses, analyses, crops, clip)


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
    analyses = [replace(a, face_boxes=()) for a in analyses]
    plans = voiced_plans([('voice-1', 0.)])
    _, characters = characters_for(plans, [(0., 1.)], [frames], [analyses], FakeClip(by_channel))
    assert len(characters) == 1
