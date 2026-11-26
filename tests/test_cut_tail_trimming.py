"""Cut evidence expires only silent holds, preserving the resolved caption."""
from dataclasses import replace

import pytest

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._4_layout.temporal import trim_post_speech_tails_at_cuts
from magic_hour_subtitles.core.models import Caption, RenderedWord, StyleConfig, SubtitleState, Word


def fixture(speech_end=2.0):
    plan = analyze_captions([Caption([Word("spoken", 1.0, speech_end)])])[0]
    word = RenderedWord("spoken", 145, 230, raw_start=1.0, raw_end=speech_end,
                        opacity=.9, scale=1.1, y_offset=3, visible_characters=4,
                        resolved_color="#F6D8A8", resolved_weight_boost=1)
    state = SubtitleState([word], 1.5, 4.0, visual_style=StyleConfig(font_size=50),
                          is_caption_entrance=True, caption_enter_progress=.8)
    return plan, state


@pytest.mark.parametrize("speech_end,cuts,expected", [
    (2.0, [2.5], 2.5),  # silent hold crosses cut
    (3.0, [2.5], 4.0),  # speech crosses cut
    (2.0, [.5, 1.8], 4.0),  # cuts before aligned speech end
    (2.0, [4.5], 4.0),  # caption is already gone
    (2.0, [3.5, 2.7, 3.0], 2.7),  # first valid cut, independent of input order
    (2.0, [], 4.0),  # no reliable evidence
    (2.0, [4.0], 4.0),  # cut exactly at existing end
])
def test_only_valid_post_speech_cut_shortens_hold(speech_end, cuts, expected):
    plan, state = fixture(speech_end)
    result, records = trim_post_speech_tails_at_cuts([state], [plan], cuts)
    assert result[0].end == expected
    assert replace(result[0], end=state.end) == state
    assert result[0].end >= speech_end
    assert bool(records) == (expected < state.end)


def test_tail_states_after_first_valid_cut_are_removed_without_touching_speech():
    plan, state = fixture()
    speech = replace(state, start=1.0, end=2.0)
    hold = replace(state, start=2.0, end=3.0)
    late_hold = replace(state, start=3.0, end=4.0)
    result, records = trim_post_speech_tails_at_cuts([speech, hold, late_hold], [plan], [2.5, 3.5])
    assert result == [speech, replace(hold, end=2.5)]
    assert result[0] is speech
    assert len(records) == 1


def test_a_hold_trimmed_at_a_cut_leaves_the_new_shot_first_frame_clear(tmp_path):
    """The decoded cut time ends the overlay before that frame; a time rounded up does not."""
    from fractions import Fraction
    from math import ceil

    from magic_hour_subtitles._5_render.compositor import _write_concat_file
    clock = Fraction(24000, 1001)
    cut = 1349 / float(clock)              # 56.26454 s, first frame of the new shot
    plan, state = fixture(speech_end=2.0)
    state = replace(state, start=55.7, end=57.0)
    plan = analyze_captions([Caption([Word("spoken", 55.0, 56.0)])])[0]
    state = replace(state, rendered_words=[replace(state.rendered_words[0], raw_start=55.0, raw_end=56.0)])
    (trimmed,), _ = trim_post_speech_tails_at_cuts([state], [plan], [cut])
    png = tmp_path / "state.png"
    from PIL import Image
    Image.new("RGBA", (4, 4)).save(png)
    concat = tmp_path / "concat.txt"
    _write_concat_file(concat, [trimmed], [png], 60.0, frame_clock=clock)
    durations = [float(line.split()[1]) for line in concat.read_text().splitlines() if line.startswith("duration")]
    shown_until = durations[0] + durations[1]
    assert round(shown_until * float(clock)) == 1349   # the old text's last frame is 1348
    assert ceil(round(cut, 3) * float(clock) - 1e-8) == 1350   # the rounded time would show it on 1349


@pytest.mark.parametrize("speech_end,expected", [
    (2.52, 2.5),   # ends within a frame of the cut: the cut ends the caption
    (2.60, 4.0),   # still spoken for more than a frame: never truncated
])
def test_speech_ending_within_a_frame_of_a_cut_ends_at_the_cut(speech_end, expected):
    plan, state = fixture(speech_end)
    result, _ = trim_post_speech_tails_at_cuts([state], [plan], [2.5], speech_tolerance=1 / 24)
    assert result[0].end == expected
