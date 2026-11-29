"""Censor beeps become "***" words; heard words and sound effects are untouched."""
import numpy as np

from magic_hour_subtitles._2_speech.canonical_speech import NORMALIZATION_STAGES
from magic_hour_subtitles._2_speech.censor_beeps import (
    CENSORED_TEXT, SAMPLE_RATE, find_censor_beeps, mark_censor_beeps)
from magic_hour_subtitles.core.models import Word


def _audio(seconds, *parts):
    """Quiet noise with ``(start, end, frequency)`` tones (frequency None: wobbling voice-like partials)."""
    rng = np.random.default_rng(0)
    audio = rng.normal(0, .005, int(seconds * SAMPLE_RATE)).astype(np.float32)
    for start, end, frequency in parts:
        t = np.arange(int(start * SAMPLE_RATE), int(end * SAMPLE_RATE)) / SAMPLE_RATE
        if frequency is None:
            pitch = 180 + 40 * np.sin(2 * np.pi * 3 * t)  # a voice glides
            tone = sum(np.sin(2 * np.pi * k * np.cumsum(pitch) / SAMPLE_RATE) / k for k in range(1, 6))
        else:
            tone = np.sin(2 * np.pi * frequency * t)
        audio[int(start * SAMPLE_RATE):int(start * SAMPLE_RATE) + len(t)] += .3 * tone.astype(np.float32)
    return audio


def test_a_steady_kilohertz_tone_is_a_beep_and_voices_are_not():
    beeps = find_censor_beeps(_audio(4., (.5, 1.4, None), (1.5, 1.8, 1000.), (2., 3., None), (3.2, 3.25, 1000.)))
    assert len(beeps) == 1
    start, end = beeps[0]
    assert abs(start - 1.5) < .05 and abs(end - 1.8) < .1
    # Low hums and short blips are not censor tones.
    assert find_censor_beeps(_audio(2., (.2, 1., 300.), (1.2, 1.25, 1000.))) == []


def test_a_beep_inside_a_sentence_becomes_a_censored_word():
    words = [Word('pick', 1., 1.2), Word('me', 1.2, 1.3), Word('up', 1.3, 1.45), Word('and', 1.45, 1.55),
             Word('me', 1.72, 1.82), Word('up.', 1.9, 2.)]
    marked = mark_censor_beeps(words, [(1.54, 1.87)])
    assert [w.text for w in marked] == ['pick', 'me', 'up', 'and', CENSORED_TEXT, 'me', 'up.']
    star = marked[4]
    assert (star.start, star.end) == (1.55, 1.72) and star.alignment_source == 'censor-beep'


def test_sound_effects_in_pauses_and_heard_swears_stay_as_they_are():
    words = [Word('test.', 1., 1.3), Word("I'm", 3.4, 3.6), Word('so', 3.6, 3.7), Word('fucking', 3.75, 4.1),
             Word('excited', 4.2, 4.6)]
    # A ding after a sentence ends, and one in a two-second pause, are not words.
    assert mark_censor_beeps(words, [(2., 2.4)]) == words
    assert mark_censor_beeps(words[:2], [(1.4, 3.3)]) == words[:2]
    # A heard swear is never touched: no beep, no change.
    assert mark_censor_beeps(words, []) == words


def test_the_beep_step_is_recorded_in_the_speech_provenance():
    assert ("mark_censor_beeps", "v1") in NORMALIZATION_STAGES


def test_a_word_heard_over_the_beep_is_shown_as_stars_once():
    # Whisper may guess the bleeped word ("f**k", "fuck,"): it is replaced, not doubled.
    for heard, shown in (('f**k', CENSORED_TEXT), ('fuck,', CENSORED_TEXT + ',')):
        words = [Word('and', 5.18, 5.26), Word(heard, 5.26, 5.45), Word('me', 5.52, 5.59)]
        assert [w.text for w in mark_censor_beeps(words, [(5.31, 5.52)])] == ['and', shown, 'me']


def test_whisper_may_not_star_out_words_it_hears():
    from types import SimpleNamespace
    from magic_hour_subtitles._2_speech.transcription import _spelled_out_suppression
    vocab = ['hello', '**', ' f', '***', 'k', '.*']
    tokenizer = SimpleNamespace(get_vocab_size=lambda: len(vocab), id_to_token=lambda i: vocab[i])
    assert _spelled_out_suppression(SimpleNamespace(hf_tokenizer=tokenizer)) == [-1, 1, 3, 5]
    # Models without a readable vocabulary keep Whisper's default suppression.
    assert _spelled_out_suppression(SimpleNamespace()) == [-1]
