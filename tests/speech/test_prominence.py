from dataclasses import replace

import numpy as np
import pytest

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles.core.models import Caption, SemanticFontRole, Word
from magic_hour_subtitles._2_speech.prominence import (
    WordProminence,
    analyze_word_prominence,
    apply_word_prominence,
    select_caption_prominence,
)


def _plan():
    words = [
        Word("the", 0.0, 0.35),
        Word("discipline", 0.45, 0.85),
        Word("changes", 0.9, 1.25),
    ]
    plan = analyze_captions([Caption(words)])[0]
    return replace(
        plan,
        semantic_font_roles=(
            SemanticFontRole.BASE,
            SemanticFontRole.TECHNICAL,
            SemanticFontRole.BASE,
        ),
    )


def test_scores_every_word_and_selects_one_meaningful_candidate():
    sample_rate = 16000
    audio = np.zeros(sample_rate * 2, dtype=np.float32)
    t = np.arange(round(0.35 * sample_rate)) / sample_rate
    audio[:len(t)] = 0.8 * np.sin(2 * np.pi * 180 * t)
    start = round(0.45 * sample_rate)
    t = np.arange(round(0.4 * sample_rate)) / sample_rate
    audio[start:start + len(t)] = np.sin(2 * np.pi * 220 * t)

    scores = analyze_word_prominence(audio, [_plan()], sample_rate=sample_rate)[0]

    assert len(scores) == 3
    assert all(0.0 <= item.score <= 1.0 for item in scores)
    assert [item.text for item in scores if item.selected] == ["discipline"]


def test_stop_words_cannot_win_the_caption_budget():
    scores = (
        WordProminence(0, "the", .95, .95, 0.0, .8, SemanticFontRole.BASE),
        WordProminence(1, "and", .90, .90, 0.0, .8, SemanticFontRole.BASE),
    )

    assert not any(item.selected for item in select_caption_prominence(scores))


def test_unavailable_audio_keeps_valid_bounded_semantic_scores():
    scores = analyze_word_prominence(np.array([], dtype=float), [_plan()])[0]

    assert len(scores) == 3
    assert all(0.0 <= item.score <= 1.0 for item in scores)


def test_video_level_budget_keeps_prominence_restrained():
    plans = [_plan() for _ in range(10)]
    scores = analyze_word_prominence(np.ones(16000 * 2), plans)

    selected = sum(item.selected for row in scores for item in row)
    assert selected <= 5


def test_selected_prominence_attaches_renderer_metadata_only():
    plan = _plan()
    score = WordProminence(
        1,
        "discipline",
        .82,
        .76,
        .88,
        .4,
        SemanticFontRole.TECHNICAL,
        selected=True,
        reasons=("semantic", "acoustic"),
    )

    updated = apply_word_prominence([plan], [(score,)])[0]

    assert updated.caption == plan.caption
    assert updated.dynamic_hero_index == 1
    assert updated.hero_score == .82
    assert updated.hero_reason == "prominence:semantic+acoustic"
    assert updated.semantic_font_roles[1] is SemanticFontRole.TECHNICAL


def test_prominence_attachment_rejects_mismatched_caption_counts():
    try:
        apply_word_prominence([_plan()], [])
    except ValueError as error:
        assert "same length" in str(error)
    else:
        raise AssertionError("mismatched prominence rows must fail")


def _spoken_audio(words, amplitudes, pitches=None, sample_rate=16000):
    audio = np.zeros(round((words[-1].end + .1) * sample_rate))
    for index, (word, amplitude) in enumerate(zip(words, amplitudes)):
        start, end = round(word.start * sample_rate), round(word.end * sample_rate)
        t = np.arange(end - start) / sample_rate
        first, last = (pitches or [(180., 180.)] * len(words))[index]
        phase = 2 * np.pi * (first * t + .5 * (last - first) / (word.end - word.start) * t ** 2)
        audio[start:end] = amplitude * np.sin(phase)
    return audio


def test_redline_loud_function_word_needs_more_than_level_in_a_two_word_phrase():
    words = [Word('we', 0., .24), Word('win.', .24, .48)]
    plan = replace(analyze_captions([Caption(words)])[0], keyword_indices=(1,))
    row = analyze_word_prominence(_spoken_audio(words, [.8, .08]), [plan], acoustic_primary=True)[0]
    assert [s.text for s in row if s.selected] == ['win.']
    assert row[0].semantic_score == 0 and row[1].semantic_score > 0
    assert row[0].rms_dbfs > row[1].rms_dbfs + 15
    assert row[0].duration_seconds == .24


def test_redline_pitch_rise_wins_when_loudness_and_duration_match():
    words = [Word('rise', 0., .4), Word('win.', .4, .8)]
    audio = _spoken_audio(words, [.3, .3], [(150., 240.), (150., 150.)])
    row = analyze_word_prominence(audio, analyze_captions([Caption(words)]), acoustic_primary=True)[0]
    assert [s.text for s in row if s.selected] == ['rise']
    assert row[0].pitch_rise_semitones > 3
    assert abs(row[1].pitch_rise_semitones) < .1


def test_redline_duration_stress_is_adjusted_for_word_syllables():
    words = [Word('beat', 0., .35), Word('discipline.', .35, .95)]
    row = analyze_word_prominence(_spoken_audio(words, [.3, .3]),
        analyze_captions([Caption(words)]), acoustic_primary=True)[0]
    # A three-syllable word is longer without necessarily being more stressed.
    assert [s.text for s in row if s.selected] == ['beat']


def test_redline_content_word_wins_near_tie_with_function_word():
    from magic_hour_subtitles._2_speech.prominence import WordProsody, _score_acoustic_phrases
    words = [Word('we', 0., .2), Word('win.', .2, .4)]
    signals = [WordProsody(confidence=1., rms_dbfs=-12., duration_per_syllable=.2)] * 2
    scores = [WordProminence(i,w.text,.5,.5,float(i),0.,SemanticFontRole.BASE)
              for i,w in enumerate(words)]
    tied = _score_acoustic_phrases(words, signals, scores)
    assert [s.text for s in tied if s.selected] == ['win.']
    louder = _score_acoustic_phrases(words,
        [replace(signals[0], rms_dbfs=-11.999), signals[1]], scores)
    assert [s.text for s in louder if s.selected] == ['win.']


def test_redline_phrase_winners_cross_visual_blocks_and_speaker_levels():
    words = [Word('we', 0., .2), Word('win.', .2, .4),
             Word('we', .6, .8), Word('win.', .8, 1.)]
    plans = analyze_captions([Caption([w]) for w in words])
    rows = analyze_word_prominence(_spoken_audio(words, [.08,.01,.8,.1]),
                                  plans, acoustic_primary=True)
    assert [s.text for row in rows for s in row if s.selected] == ['win.', 'win.']
    assert abs(rows[0][0].acoustic_score - rows[2][0].acoustic_score) < 1e-5
    assert [p.caption.words[0] for p in plans] == words


def test_redline_missing_silent_or_invalid_audio_has_explicit_phrase_fallback():
    words = [Word('we',0.,.2),Word('win.',.2,.4),Word('yes.',1.,1.2)]
    plans = analyze_captions([Caption(words[:2]),Caption(words[2:])])
    for audio in (np.array([]), np.zeros(20000), np.full(20000,np.nan)):
        rows = analyze_word_prominence(audio, plans, acoustic_primary=True)
        winners = [s for row in rows for s in row if s.selected]
        assert len(winners) == 2
        assert all(s.acoustic_confidence == 0 and 'stress:unavailable' in s.reasons for s in winners)


def test_redline_rejects_sub_frame_interval_as_acoustic_evidence():
    words = [Word('we',0.,.02),Word('win.',.02,.3)]
    row = analyze_word_prominence(_spoken_audio(words,[1.,.2]),
        analyze_captions([Caption(words)]),acoustic_primary=True)[0]
    assert row[0].acoustic_confidence == 0
    assert [s.text for s in row if s.selected] == ['win.']


def test_redline_stress_uses_the_normalized_audio_clock():
    from unittest.mock import patch
    words = [Word('we',.5,.7),Word('win.',.8,1.)]
    samples = _spoken_audio([replace(w,start=w.start-.5,end=w.end-.5) for w in words],[.8,.05])
    with patch('magic_hour_subtitles._2_speech.prominence.decode_audio_mono',return_value=samples), \
         patch('magic_hour_subtitles._2_speech.alignment._audio_time_offset',return_value=.5):
        row = analyze_word_prominence('offset.mp4',analyze_captions([Caption(words)]),
                                     acoustic_primary=True)[0]
    assert [s.text for s in row if s.selected] == ['win.']
    assert abs(row[0].rms_dbfs - 20*np.log10(.8/np.sqrt(2))) < .01


def test_spoken_phrases_reuse_abbreviation_and_pause_rules():
    from magic_hour_subtitles._2_speech.caption_chunker import spoken_phrase_ranges
    words = [Word('Dr.',0.,.2),Word('Smith.',.2,.4),Word('hello',.4,.6),
             Word('again',1.21,1.4)]
    assert [list(r) for r in spoken_phrase_ranges(words)] == [[0,1],[2],[3]]


def _stress_fixture(texts):
    from magic_hour_subtitles._2_speech.prominence import WordProsody
    words = [Word(t, i * .4, (i + 1) * .4) for i, t in enumerate(texts)]
    signals = [WordProsody(confidence=1., rms_dbfs=-20.,
                          duration_per_syllable=.2) for _ in words]
    scores = [WordProminence(i, w.text, .5, .5, .5, 0., SemanticFontRole.BASE)
              for i, w in enumerate(words)]
    return words, signals, scores


@pytest.mark.parametrize('text', ['pretty', 'Mam', 'we', 'This', "It's"])
@pytest.mark.parametrize('margin', [.099, .100, .101])
def test_redline_function_degree_and_honorific_words_require_clear_margin(text, margin):
    from magic_hour_subtitles._2_speech.prominence import _score_acoustic_phrases
    words, signals, scores = _stress_fixture(['bold', 'bright', text, 'strong', 'clear.'])
    signals[2] = replace(signals[2], duration_per_syllable=.2 + margin * .36 / .35)
    scores[2] = replace(scores[2], semantic_score=1.)
    row = _score_acoustic_phrases(words, signals, scores)
    assert row[2].acoustic_score - row[0].acoustic_score == pytest.approx(margin)
    assert row[2].selected == (margin >= .10)
    assert sum(s.selected for s in row) == 1


@pytest.mark.parametrize('lead', [.019, .020, .021])
def test_redline_last_content_word_has_a_bounded_nuclear_accent_lead(lead):
    from magic_hour_subtitles._2_speech.prominence import _score_acoustic_phrases
    words, signals, scores = _stress_fixture(['bold', 'bright', 'strong', 'clear', 'sharp.'])
    signals[2] = replace(signals[2], duration_per_syllable=.2 + lead * .36 / .35)
    scores[0] = replace(scores[0], semantic_score=.9)
    row = _score_acoustic_phrases(words, signals, scores)
    # Semantic preference does not override the phrase-final default accent.
    assert next(s.word_index for s in row if s.selected) == (4 if lead <= .02 else 2)


def test_redline_additive_energy_and_pitch_trends_do_not_change_scores():
    from magic_hour_subtitles._2_speech.prominence import _score_acoustic_phrases
    words, signals, scores = _stress_fixture(['bold', 'bright', 'strong', 'clear', 'sharp.'])
    signals = [replace(s, rms_dbfs=-20. + (8. if i == 2 else 0.),
                       pitch_peak_semitones=85. + (5. if i == 2 else 0.))
               for i, s in enumerate(signals)]
    baseline = _score_acoustic_phrases(words, signals, scores)
    shifted = _score_acoustic_phrases(words, [replace(s,
        rms_dbfs=s.rms_dbfs + 12. - 4.*i,
        pitch_peak_semitones=s.pitch_peak_semitones + 10. - 2.*i)
        for i, s in enumerate(signals)], scores)
    assert [s.acoustic_score for s in baseline] == pytest.approx([s.acoustic_score for s in shifted])
    assert [s.word_index for s in shifted if s.selected] == [2]


def test_redline_short_be_and_of_cannot_win_over_content():
    from magic_hour_subtitles._2_speech.prominence import _score_acoustic_phrases
    words, signals, scores = _stress_fixture(['be', 'of', 'strong.'])
    words[0] = replace(words[0], end=words[0].start+.06)
    words[1] = replace(words[1], end=words[1].start+.04)
    signals[:2] = [replace(s, rms_dbfs=0., duration_per_syllable=d)
                   for s, d in zip(signals, [.06, .04])]
    row = _score_acoustic_phrases(words, signals, scores)
    assert [s.text for s in row if s.selected] == ['strong.']
    assert all(s.acoustic_confidence == 0 for s in row[:2])


def test_redline_duration_eligibility_accepts_either_evidence_threshold():
    from magic_hour_subtitles._2_speech.prominence import _score_acoustic_phrases
    words, signals, scores = _stress_fixture(['bold.'])
    for elapsed, per_syllable, eligible in [(.079,.079,False),(.08,.08,True),
                                           (.119,.0595,False),(.12,.06,True)]:
        row = _score_acoustic_phrases([replace(words[0],end=elapsed)],
              [replace(signals[0],duration_per_syllable=per_syllable)],scores)
        assert bool(row[0].acoustic_confidence) == eligible
        assert row[0].selected  # Even unavailable phrases retain explicit coverage.


def test_redline_all_function_word_phrase_retains_one_highlight():
    from magic_hour_subtitles._2_speech.prominence import _score_acoustic_phrases
    words, signals, scores = _stress_fixture(['you', 'and', 'me.'])
    row = _score_acoustic_phrases(words, signals, scores)
    assert sum(s.selected for s in row) == 1
    assert all(np.isfinite(s.acoustic_score) for s in row)


def test_low_confidence_ctc_word_cannot_receive_acoustic_or_semantic_fallback_accent():
    from magic_hour_subtitles._2_speech.prominence import _score_acoustic_phrases
    words, signals, scores = _stress_fixture(['voice', 'choke.'])
    words[1] = replace(words[1], alignment_score=.02)
    signals[1] = replace(signals[1], rms_dbfs=0., duration_per_syllable=1.)
    row = _score_acoustic_phrases(words, signals, scores)
    assert [s.text for s in row if s.selected] == ['voice']
    assert row[1].acoustic_confidence == 0.
    words = [replace(w, alignment_score=.02) for w in words]
    row = _score_acoustic_phrases(words, [replace(s, confidence=0.) for s in signals], scores)
    assert not any(s.selected for s in row)
