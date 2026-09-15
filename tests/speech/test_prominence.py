from dataclasses import replace

import numpy as np

from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.models import Caption, SemanticFontRole, Word
from magic_hour_subtitles.speech.prominence import (
    WordProminence,
    analyze_word_prominence,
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
