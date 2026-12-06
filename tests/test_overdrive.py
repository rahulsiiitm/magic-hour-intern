"""Overdrive (motorbike POV edit): one word at a time; intense words fill the frame."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from magic_hour_subtitles._3_creative.style import keyword_card_treatments as cards
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.template_registry import (
    FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG, resolve_production_template)
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (
    LayoutConfig, RenderedWord, StyleConfig, SubtitleState, VideoInfo, Word)

VIDEO = VideoInfo(1920, 1080, 30.0, 12.0)
PORTRAIT = VideoInfo(1080, 1920, 30.0, 12.0)
SPEC = TEMPLATE_CATALOG["overdrive"]


def one_word_plans(texts, step=.5):
    return [SimpleNamespace(caption=SimpleNamespace(words=[Word(t, i * step, i * step + step - .05)],
                                                    start=i * step, end=i * step + step - .05))
            for i, t in enumerate(texts)]


def one_word_states(texts, step=.5):
    return [SubtitleState([RenderedWord(t, 960, 520)], i * step, i * step + step - .05)
            for i, t in enumerate(texts)]


def style_for(video=VIDEO):
    style, _ = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    return apply_caption_style_preset(style, SPEC.preset)


def test_is_a_final_template_without_a_person_matte():
    assert "overdrive" in FINAL_TEMPLATE_IDS
    assert resolve_production_template(explicit_template="overdrive").template is SPEC
    assert SPEC.background_card is cards.OVERDRIVE and not cards.OVERDRIVE.behind


def test_every_word_is_its_own_block():
    from magic_hour_subtitles.pipeline import _segment_caption_group
    words = [Word(t, i * .3, i * .3 + .25) for i, t in enumerate("if someone's having a negative, thought".split())]
    run = SimpleNamespace(template_selection=SimpleNamespace(template=SPEC), style_behavior=None,
                          resolved_layout=None, analysis_options={}, portrait=False, engine=None)
    captions = _segment_caption_group(run, words)
    assert [[w.text for w in c.words] for c in captions] == [[w.text] for w in words]


def test_intense_words_fill_the_frame_at_least_four_seconds_apart_the_heaviest_first():
    texts = ["i", "was", "angry", "and", "angry", "at", "god", "so", "sorry", "now", "i", "feel", "alone"]
    states, compositor, records = cards.plan_keyword_cards(
        one_word_states(texts), one_word_plans(texts), VIDEO, [], style_for(), cards.OVERDRIVE)
    picked = [(r["text"], r["start"]) for r in records]
    # "god" (3 s) outranks "angry" (1 s, 2 s), "sorry" (4 s) and "alone" (6 s): all within 4 s of it.
    assert picked == [("GOD", 3.0)]
    assert not compositor["dense_person_matte"]
    assert all(b["mode"] == "FOREGROUND" for b in compositor["headline_blocks"])
    # One place: the picked word's caption is replaced by the giant card.
    small = [w.text for s in states for w in s.rendered_words if w.resolved_font_path is None]
    assert "god" not in small and small.count("angry") == 2


def test_giant_word_is_stretched_to_the_frame_width_translucent_and_red_when_heaviest():
    for video in (VIDEO, PORTRAIT):
        for text in ("GOD", "SORRY"):
            geometry = cards.fit_card(text, video, cards.OVERDRIVE)
            x0, _, x1, _ = geometry.card
            assert abs((x1 - x0) - .88 * video.width) <= 2
            assert geometry.scale_x >= 1
    assert cards.fit_card("GOD", VIDEO, cards.OVERDRIVE).scale_x > cards.fit_card("SORRY", VIDEO, cards.OVERDRIVE).scale_x
    texts = ["oh", "my", "god,"]
    _, _, records = cards.plan_keyword_cards(one_word_states(texts), one_word_plans(texts), VIDEO, [],
                                             style_for(), cards.OVERDRIVE)
    assert [r["text"] for r in records] == ["GOD"]  # punctuation dropped
    states, _, _ = cards.plan_keyword_cards(one_word_states(texts), one_word_plans(texts), VIDEO, [],
                                            style_for(), cards.OVERDRIVE)
    giant = [w for s in states for w in s.rendered_words if w.resolved_font_path][0]
    assert giant.resolved_color == "#E0182D" and giant.opacity == .6 and giant.scale_x > 1


def test_stretched_word_renders_wider_about_its_centre():
    style = style_for()
    word = RenderedWord("GOD", 960, 600, scale=2.)
    plain = SubtitleRenderer(VIDEO, style).render(SubtitleState([word], 0, 1)).getbbox()
    wide = SubtitleRenderer(VIDEO, style).render(SubtitleState([replace_x(word, 2.)], 0, 1)).getbbox()
    assert (wide[2] - wide[0]) > 1.8 * (plain[2] - plain[0])
    assert abs((wide[0] + wide[2]) / 2 - 960) <= 3 and wide[1] == plain[1]


def test_words_blend_by_difference_with_no_shadow_and_giant_words_stay_normal():
    style = style_for()
    assert SPEC.text_blend_mode == "difference"
    assert style.shadow_alpha == 0 and not style.white_glow_enabled and not style.black_glow_enabled
    texts = ["i", "was", "angry"]
    out, _, _ = cards.plan_keyword_cards(one_word_states(texts), one_word_plans(texts), VIDEO, [],
                                         style_for(), cards.OVERDRIVE)
    giant = next(s for s in out if any(w.resolved_font_path for w in s.rendered_words))
    assert giant.visual_style.text_blend_mode == "normal"
    caption = next(s for s in out if s.rendered_words and not s.rendered_words[0].resolved_font_path)
    assert caption.rendered_words[0].scale_x == 1


def replace_x(word, factor):
    from dataclasses import replace
    return replace(word, scale_x=factor)


def test_a_word_too_wide_for_the_frame_shrinks_to_fit():
    style = style_for(PORTRAIT)
    texts = ["responsibilities"]
    # Shown in capitals; layout had slotted the oversized word off-centre.
    states = [SubtitleState([RenderedWord("responsibilities", 700, 900)], 0, .5)]
    out, _, _ = cards.plan_keyword_cards(states, one_word_plans(texts), PORTRAIT, [], style, cards.OVERDRIVE)
    box = SubtitleRenderer(PORTRAIT, style).render(out[0]).getbbox()
    assert box[0] >= 0 and box[2] <= PORTRAIT.width and abs((box[0] + box[2]) / 2 - 540) <= 3


def test_caption_words_show_no_punctuation():
    texts = ["connotation?", "yeah,"]
    out, _, _ = cards.plan_keyword_cards(one_word_states(texts), one_word_plans(texts), VIDEO, [],
                                         style_for(), cards.OVERDRIVE)
    assert [w.text for s in out for w in s.rendered_words] == ["connotation", "yeah"]


def test_an_intense_word_on_a_cut_is_still_picked():
    from dataclasses import replace
    from magic_hour_subtitles.core.models import FrameAnalysis
    texts = ["not", "angry"]
    blank = np.zeros((9, 16), np.uint8)
    analyses = [replace(FrameAnalysis(t / 10, t, 16, 9, blank, blank, blank), scene_cut=t == 7) for t in range(12)]
    _, _, records = cards.plan_keyword_cards(one_word_states(texts), one_word_plans(texts), VIDEO, analyses,
                                             style_for(), cards.OVERDRIVE)
    assert [r["text"] for r in records] == ["ANGRY"]


def test_giant_word_cuts_in_whole_and_fades_out_at_its_end():
    texts = ["so", "angry"]
    states, _, _ = cards.plan_keyword_cards(one_word_states(texts), one_word_plans(texts), VIDEO, [],
                                            style_for(), cards.OVERDRIVE)
    giant = [(s.start, w.opacity) for s in states for w in s.rendered_words if w.resolved_font_path]
    assert giant[0] == (.5, .6)
    fading = [o for t, o in giant if t > .5]
    assert fading == sorted(fading, reverse=True) and fading[-1] < .2
    assert giant[-1][0] >= .95 - cards.OVERDRIVE.motion.fade_out_seconds - 1e-6


def test_beat_score_rewards_stress_timing_and_penalises_repeats():
    E = cards.BeatEvidence
    word = lambda text, start, end: [Word(text, start, end)]
    assert cards.beat_score(word("alone", 0, .3), E(median_duration=.3, pause_after=.1)) == 0
    assert cards.beat_score(word("alone", 0, .6), E(median_duration=.3, pause_after=.1)) == 1  # drawn out x2
    assert cards.beat_score(word("alone.", 0, .3), E(median_duration=.3, pause_after=.4)) == 2  # end + pause
    assert cards.beat_score(word("alone!", 0, .3), E(median_duration=.3, cut_distance=0.)) == 2.5  # "!" + cut
    assert cards.beat_score(word("god", 0, .3), E(heavy=True, median_duration=.3, repeated=True)) == 1


def test_the_strongest_beat_wins_and_every_giant_word_is_red():
    # "tired" comes first but is plain; "alone" is drawn out and ends a sentence; "dead" is heavy.
    texts = ["tired", "and", "alone.", "so", "dead"]
    plans = one_word_plans(texts, step=.5)
    plans[2].caption.words[0] = Word("alone.", 1.0, 1.9)
    _, _, records = cards.plan_keyword_cards(one_word_states(texts), plans, VIDEO, [], style_for(), cards.OVERDRIVE)
    assert [r["text"] for r in records] == ["DEAD"]
    states, _, _ = cards.plan_keyword_cards(one_word_states(texts[:3]), plans[:3], VIDEO, [], style_for(),
                                            cards.OVERDRIVE)
    giant = [w for s in states for w in s.rendered_words if w.resolved_font_path]
    assert {w.text for w in giant} == {"ALONE"}
    assert all((w.resolved_color or cards.OVERDRIVE.text_color) == "#E0182D" for w in giant)


def test_no_shadow_survives_style_resolution():
    from magic_hour_subtitles._3_creative.style.visual_style_plan import (
        apply_visual_style_plan_to_style, resolve_visual_style_plan)
    style = style_for()
    plan = resolve_visual_style_plan(VIDEO, style, caption_style_preset=SPEC.preset, preset_source="template")
    resolved = apply_visual_style_plan_to_style(style, plan)
    assert resolved.shadow_alpha == 0
    word = RenderedWord("SAY", 960, 600, scale=2.)
    support, glyphs = SubtitleRenderer(VIDEO, resolved).render_layers(SubtitleState([word], 0, 1))
    assert support.getbbox() is None and glyphs.getbbox() is not None


def test_words_stay_pinned_on_the_centre_line_over_a_face():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    from magic_hour_subtitles.core.models import Caption, FaceDirectionEvidence, FrameAnalysis
    empty = np.zeros((90, 160), dtype=np.uint8)
    face = (FaceDirectionEvidence((.35, .4, .65, .6), 'frontal', .95),)
    frames = [FrameAnalysis(i * .2, i, 160, 90, empty, empty, empty, face_directions=face if i < 5 else ())
              for i in range(10)]
    plans = analyze_captions([Caption([Word('steady', i * .5, i * .5 + .4)]) for i in range(4)])
    def placed(pinned):
        return PlacementPlanner(VIDEO, LayoutConfig(), production=True).plan_reading_line(
            plans, frames, [(400, 130)] * 4, safe_area=resolve_platform_safe_area(None, 1920, 1080),
            anchor=SPEC.reading_line_anchor, pinned=pinned)
    assert len({p.placement.y for p in placed(False)}) > 1
    assert SPEC.reading_line_pinned and {p.placement.y for p in placed(True)} == {round(.49 * 1080 - 65)}


def test_a_word_clears_shortly_after_it_is_spoken_unless_the_next_follows_at_once():
    from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
    from magic_hour_subtitles._3_creative.style.template_adaptation import hold_until_next
    from magic_hour_subtitles.core.models import Caption
    # The reference clears "angry" 0.16 s after it is spoken and leaves the pause blank.
    words = [Word("angry", 1.02, 1.61), Word("im", 1.98, 2.21), Word("just", 2.3, 2.65)]
    held = hold_until_next(analyze_captions([Caption([w]) for w in words]), SPEC.hold_gap_seconds, 9.)
    assert [round(h.hold_until, 2) for h in held] == [1.76, 2.3, 2.8]


def test_a_word_aligned_far_too_long_starts_only_just_before_it_ends():
    from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
    from magic_hour_subtitles._3_creative.style.template_adaptation import trim_stretched_onsets
    from magic_hour_subtitles.core.models import Caption
    # Over music "If" aligned to 21.34-22.22; it is spoken at about 22.0. "angry" is genuinely drawn out.
    words = [Word("If", 21.34, 22.22), Word("angry,", 1.02, 1.61)]
    trimmed = trim_stretched_onsets(analyze_captions([Caption([w]) for w in words]))
    assert [(round(p.caption.start, 2), p.caption.end) for p in trimmed] == [(21.9, 22.22), (1.02, 1.61)]
    assert SPEC.trim_stretched_onsets


def test_a_music_beat_on_a_word_onset_adds_one():
    word = [Word("alone", 2., 2.3)]
    assert cards.beat_score(word, cards.BeatEvidence(median_duration=.3, music_distance=.05)) == 1
    assert cards.beat_score(word, cards.BeatEvidence(median_duration=.3, music_distance=.2)) == 0


def test_the_word_on_the_music_beat_wins():
    texts = ["so", "tired", "and", "alone", "now"]
    beats = (1.5,)  # on "alone", not "tired"
    _, _, records = cards.plan_keyword_cards(one_word_states(texts), one_word_plans(texts), VIDEO, [],
                                             style_for(), cards.OVERDRIVE, beats)
    assert [(r["text"], r["beat_score"]) for r in records] == [("ALONE", 1.)]
    _, _, records = cards.plan_keyword_cards(one_word_states(texts), one_word_plans(texts), VIDEO, [],
                                             style_for(), cards.OVERDRIVE)
    assert [r["text"] for r in records] == ["TIRED"]


def test_music_beats_need_a_steady_bass_pulse():
    from magic_hour_subtitles._2_speech.prosody import music_beats
    rate, seconds = 16000, 8
    t = np.arange(rate * seconds) / rate
    kicks = np.zeros_like(t)
    for start in np.arange(.25, seconds, .5):
        n = (t >= start) & (t < start + .12)
        kicks[n] = np.sin(2 * np.pi * 60 * (t[n] - start)) * np.exp(-(t[n] - start) * 30)
    beats = music_beats((kicks + .01 * np.random.default_rng(0).standard_normal(t.size)).astype(np.float32), rate)
    assert len(beats) >= 12 and all(min(abs(b - s) for s in np.arange(.25, seconds, .5)) <= .03 for b in beats)
    # The same hits at random times: no steady beat, so no music.
    rng = np.random.default_rng(1)
    loose = np.zeros_like(t)
    for start in np.sort(rng.uniform(0, seconds - .2, 16)):
        n = (t >= start) & (t < start + .12)
        loose[n] = np.sin(2 * np.pi * 60 * (t[n] - start)) * np.exp(-(t[n] - start) * 30)
    assert music_beats(loose.astype(np.float32), rate) == ()


def test_music_in_one_part_of_a_long_track_keeps_its_beats_there():
    from magic_hour_subtitles._2_speech.prosody import music_beats
    rate = 16000
    t = np.arange(rate * 64) / rate
    audio = np.zeros_like(t)
    rng = np.random.default_rng(2)
    loose = np.sort(rng.uniform(0, 30, 40))
    steady = np.arange(40.25, 64, .5)
    for start in (*loose, *steady):
        n = (t >= start) & (t < start + .12)
        audio[n] = np.sin(2 * np.pi * 60 * (t[n] - start)) * np.exp(-(t[n] - start) * 30)
    beats = music_beats(audio.astype(np.float32), rate)
    assert beats and min(beats) >= 30 and len(beats) >= 30


def test_a_video_without_an_audio_stream_has_no_music_beats(tmp_path):
    from magic_hour_subtitles._0_media.ffmpeg import run_ffmpeg
    from magic_hour_subtitles.pipeline import _music_beats
    video = tmp_path / "no_audio.mp4"
    run_ffmpeg("-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=1", "-pix_fmt", "yuv420p", str(video))
    run = SimpleNamespace(music_beat_times=None, audio_source=video, creative_diagnostics={},
                          mono_audio=lambda: np.array([], dtype=np.float32))
    assert _music_beats(run) == ()
    assert run.creative_diagnostics["music_beats"] == dict(count=0)


def _grounds(lumas):
    """One frame analysis per state start (0, 1, 2 ... s): flat gray ground,
    or (left, right) halves."""
    from magic_hour_subtitles.core.models import FrameAnalysis
    frames = []
    for i, luma in enumerate(lumas):
        left, right = luma if isinstance(luma, tuple) else (luma, luma)
        gray = np.full((90, 160), left, np.uint8)
        gray[:, 80:] = right
        empty = np.zeros_like(gray)
        frames.append(FrameAnalysis(float(i), i * 30, 160, 90, empty, empty, empty, gray_map=gray))
    return frames


def _resolve(lumas, analyses=None):
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.readability import resolve_difference_video_fill
    style = replace(style_for(), text_blend_mode="difference")
    states = [SubtitleState([RenderedWord("START", 960, 520)], float(i), i + .45) for i in range(len(lumas))]
    return resolve_difference_video_fill(states, style, VIDEO, _grounds(lumas) if analyses is None else analyses,
                                         [[(700, 450, 1220, 600)]] * len(lumas))


def test_words_are_one_and_a_half_times_the_references_size():
    """Founder 2026-11-28: 1.5x the reference's 9.7% ink."""
    assert (SPEC.font_height_ratio, SPEC.landscape_font_height_ratio) == (.105, .1886)
    assert SPEC.version == 3


def test_silver_stays_on_every_word_unless_most_words_fail():
    """Three failing words of five (60%, as on the road POV) keep silver."""
    states, record = _resolve([15, 115, 230, 115, (15, 235)])  # dark, mid, bright, mid, mixed
    assert record["fill"] == "difference" and record["failing_share"] == .6
    assert all(s.rendered_words[0].resolved_blend_mode is None for s in states)


def test_too_many_failing_words_turn_every_word_translucent_white():
    """Four failing words of five (80%): the whole video switches, the good word too."""
    states, record = _resolve([15, 115, (15, 235), 115, 115])
    assert record["fill"] == "translucent white" and record["failing_share"] == .8
    assert [w["fails"] for w in record["words"]] == [False, True, True, True, True]
    for state in states:
        word = state.rendered_words[0]
        assert (word.resolved_blend_mode, word.resolved_color, word.opacity) == ("normal", "#FFFFFF", .85)


def test_without_evidence_the_authored_fill_is_kept():
    states, record = _resolve([115], analyses=[])
    assert states[0].rendered_words[0].resolved_blend_mode is None
    assert record["words_judged"] == 0 and record["fill"] == "difference"


def test_the_white_choice_survives_plan_serialization():
    from magic_hour_subtitles._3_creative.creative_plan_io import _execution_decode, _execution_encode
    (state, *_), _ = _resolve([115, 115])
    assert _execution_decode(_execution_encode(state, {})) == state


def test_coverage_follows_a_trimmed_music_stretched_onset():
    # Stress render 2026-11-30 (sung "Let" at 0.00-0.85 s): Overdrive shows the
    # word from 0.46 s, so state coverage checks the captions' own timings.
    from types import SimpleNamespace
    import pytest
    from magic_hour_subtitles.core.models import Caption, Word
    from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
    from magic_hour_subtitles._3_creative.style.template_adaptation import trim_stretched_onsets
    from magic_hour_subtitles.pipeline_support import _validate_state_coverage
    words = [Word("Let", 0., .85), Word("me", 1.08, 1.67)]
    plans = trim_stretched_onsets(analyze_captions([Caption([w]) for w in words]))
    states = [SimpleNamespace(start=p.caption.words[0].start, end=p.caption.words[0].end) for p in plans]
    assert states[0].start > words[0].start + .15
    _validate_state_coverage([w for p in plans for w in p.caption.words], states, progressive=True)
    with pytest.raises(AssertionError):
        _validate_state_coverage(words, states, progressive=True)
