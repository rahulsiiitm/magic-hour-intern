from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._2_speech.caption_chunker import chunk_words
from magic_hour_subtitles.core.models import (
    Caption,
    LayoutConfig,
    PipelineConfig,
    StyleConfig,
    SubtitleState,
    VideoInfo,
    Word,
)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_transcript_words


def _words(*tokens: str, gap: float = 0.02) -> list[Word]:
    words = []
    cursor = 0.0
    for token in tokens:
        words.append(Word(token, cursor, cursor + 0.1))
        cursor += 0.1 + gap
    return words


class TranscriptNormalizerTests(unittest.TestCase):
    def assert_normalized(self, source: tuple[str, ...], expected: list[str]) -> None:
        self.assertEqual(
            [word.text for word in normalize_transcript_words(_words(*source))],
            expected,
        )

    def test_merges_gpu(self):
        self.assert_normalized(("G", "P", "U"), ["GPU"])

    def test_merges_rtx(self):
        self.assert_normalized(("R", "T", "X"), ["RTX"])

    def test_merges_cpu(self):
        self.assert_normalized(("C", "P", "U"), ["CPU"])

    def test_merges_ai(self):
        self.assert_normalized(("A", "I"), ["AI"])

    def test_merges_hdmi(self):
        self.assert_normalized(("H", "D", "M", "I"), ["HDMI"])

    def test_merges_oled(self):
        self.assert_normalized(("O", "L", "E", "D"), ["OLED"])

    def test_merges_lowercase_to_canonical_uppercase(self):
        self.assert_normalized(("g", "p", "u"), ["GPU"])

    def test_preserves_outer_timestamps_and_aggregates_metadata(self):
        source = [
            Word("G", 1.00, 1.10, confidence=0.91, asr_start=0.99,
                 asr_end=1.10, aligned_start=1.00, aligned_end=1.10,
                 alignment_score=0.92),
            Word("P", 1.11, 1.20, confidence=0.82, asr_start=1.11,
                 asr_end=1.21, aligned_start=1.11, aligned_end=1.20,
                 alignment_score=0.80),
            Word("U", 1.21, 1.30, confidence=0.88, asr_start=1.20,
                 asr_end=1.31, aligned_start=1.21, aligned_end=1.30,
                 alignment_score=0.86),
        ]

        merged = normalize_transcript_words(source)[0]

        self.assertEqual((merged.start, merged.end), (1.00, 1.30))
        self.assertEqual((merged.asr_start, merged.asr_end), (0.99, 1.31))
        self.assertEqual((merged.aligned_start, merged.aligned_end), (1.00, 1.30))
        self.assertEqual(merged.confidence, 0.82)
        self.assertEqual(merged.alignment_score, 0.80)

    def test_normal_words_remain_unchanged(self):
        source = _words("graphics", "performance", "is", "good")
        result = normalize_transcript_words(source)
        self.assertEqual(result, source)
        self.assertTrue(all(actual is original for actual, original in zip(result, source)))

    def test_i_am_does_not_merge(self):
        self.assert_normalized(("I", "am"), ["I", "am"])

    def test_a_person_does_not_merge(self):
        self.assert_normalized(("A", "person"), ["A", "person"])

    def test_large_gap_prevents_whole_sequence_merge(self):
        source = [Word("G", 0.0, 0.1), Word("P", 0.5, 0.6), Word("U", 0.61, 0.7)]
        self.assertEqual(
            [word.text for word in normalize_transcript_words(source)],
            ["G", "P", "U"],
        )

    def test_known_acronym_allows_aligned_two_hundred_ms_gap(self):
        source = [
            Word("R", 0.0, 0.1),
            Word("T", 0.3, 0.4),
            Word("X", 0.6, 0.7),
        ]
        self.assertEqual(
            [word.text for word in normalize_transcript_words(source)],
            ["RTX"],
        )

    def test_punctuation_between_letters_blocks_merge(self):
        self.assert_normalized(("G,", "P", "U"), ["G,", "P", "U"])

    def test_terminal_punctuation_is_preserved(self):
        self.assert_normalized(("G", "P", "U,"), ["GPU,"])

    def test_mixed_sequence_preserves_surrounding_words(self):
        self.assert_normalized(
            ("the", "G", "P", "U", "is", "fast"),
            ["the", "GPU", "is", "fast"],
        )

    def test_unknown_acronym_is_left_unchanged(self):
        self.assert_normalized(("X", "Q", "R"), ["X", "Q", "R"])

    def test_low_confidence_letter_prevents_merge(self):
        source = _words("R", "T", "X")
        source[1].confidence = 0.2
        self.assertEqual(
            [word.text for word in normalize_transcript_words(source)],
            ["R", "T", "X"],
        )

    def test_input_objects_are_not_mutated(self):
        source = _words("G", "P", "U")
        original_values = [(word.text, word.start, word.end) for word in source]

        result = normalize_transcript_words(source)

        self.assertEqual(
            [(word.text, word.start, word.end) for word in source],
            original_values,
        )
        self.assertIsNot(result[0], source[0])

    def test_chunking_and_semantics_receive_one_acronym_token(self):
        normalized = normalize_transcript_words(_words("the", "G", "P", "U", "is", "fast"))
        captions = chunk_words(normalized)
        plans = analyze_captions(captions)

        flattened = [word.text for caption in captions for word in caption.words]
        planned = [word.text for plan in plans for word in plan.caption.words]
        self.assertEqual(flattened, ["the", "GPU", "is", "fast"])
        self.assertEqual(planned, flattened)


class TranscriptNormalizerPipelineTests(unittest.TestCase):
    @patch("magic_hour_subtitles.pipeline.compose")
    @patch("magic_hour_subtitles.pipeline.LayoutEngine")
    @patch("magic_hour_subtitles.pipeline.analyze_captions")
    @patch("magic_hour_subtitles.pipeline.chunk_words")
    @patch("magic_hour_subtitles.pipeline.transcribe")
    @patch("magic_hour_subtitles.pipeline.extract_audio")
    def test_pipeline_normalizes_once_before_chunking_and_analysis(
        self,
        extract_audio,
        transcribe,
        chunk_words_mock,
        analyze_captions_mock,
        layout_engine,
        _compose,
    ):
        raw_words = _words("the", "G", "P", "U", "is", "fast")
        transcribe.return_value = raw_words
        chunk_words_mock.side_effect = lambda words, **_kwargs: [Caption(list(words))]
        analyze_captions_mock.side_effect = analyze_captions
        layout_engine.return_value.build_dynamic_states.return_value = [
            SubtitleState(start=index * 0.2, end=(index + 1) * 0.2)
            for index in range(4)
        ]
        extract_audio.side_effect = lambda _source, target: Path(target).write_bytes(b"audio")

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            input_path = temp / "input.mp4"
            input_path.write_bytes(b"video")
            run_pipeline(
                PipelineConfig(
                    input_video=input_path,
                    output_video=temp / "output.mp4",
                    style=StyleConfig(font_path="font.ttf", font_size=40),
                    layout=LayoutConfig(margin_x=20, margin_y=20),
                    dynamic_captions=True,
                ),
                video_info=VideoInfo(320, 240, 30.0, 1.0),
            )

        chunked_words = chunk_words_mock.call_args.args[0]
        analyzed_captions = analyze_captions_mock.call_args.args[0]
        self.assertEqual(
            [word.text for word in chunked_words],
            ["The", "GPU", "is", "fast"],
        )
        self.assertEqual(
            [word.text for word in analyzed_captions[0].words],
            ["The", "GPU", "is", "fast"],
        )

    def test_merges_split_comma_thousands(self):
        source = _words("It", "weighs", "over", "14", ",000", "tons")
        normalized = normalize_transcript_words(source)
        self.assertEqual(
            [w.text for w in normalized],
            ["It", "weighs", "over", "14,000", "tons"],
        )

    def test_merges_multiple_comma_thousands(self):
        source = _words("cost", "1", ",000", ",000", "dollars")
        normalized = normalize_transcript_words(source)
        self.assertEqual(
            [w.text for w in normalized],
            ["cost", "1,000,000", "dollars"],
        )

    def test_merges_trailing_comma_digits(self):
        source = _words("about", "14,", "000", "people")
        normalized = normalize_transcript_words(source)
        self.assertEqual(
            [w.text for w in normalized],
            ["about", "14,000", "people"],
        )

    def test_merges_split_decimals_and_currency(self):
        source = _words("pi", "is", "3", ".14", "cost", "$", "50")
        normalized = normalize_transcript_words(source)
        self.assertEqual(
            [w.text for w in normalized],
            ["pi", "is", "3.14", "cost", "$50"],
        )

    def test_preserves_raw_asr_provenance_and_outer_timing_on_numeric_merge(self):
        w1 = Word("14", 5.38, 5.84, confidence=0.92, asr_start=5.38, asr_end=5.84)
        w2 = Word(",000", 5.84, 6.32, confidence=0.88, asr_start=5.84, asr_end=6.32)
        from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_numeric_words
        merged = normalize_numeric_words([w1, w2])
        self.assertEqual(len(merged), 1)
        m = merged[0]
        self.assertEqual(m.text, "14,000")
        self.assertEqual(m.start, 5.38)
        self.assertEqual(m.end, 6.32)
        self.assertEqual(m.asr_start, 5.38)
        self.assertEqual(m.asr_end, 6.32)
        self.assertAlmostEqual(m.confidence, 0.88)

    def test_numeric_gap_exceeded_does_not_merge(self):
        w1 = Word("14", 1.0, 1.5)
        w2 = Word(",000", 2.5, 3.0)  # 1.0s gap > 0.5s threshold
        from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_numeric_words
        result = normalize_numeric_words([w1, w2])
        self.assertEqual(len(result), 2)
        self.assertEqual([w.text for w in result], ["14", ",000"])

    def test_isolated_comma_thousand_expands_in_alignment_text(self):
        from magic_hour_subtitles._2_speech.alignment import _alignment_text
        self.assertEqual(_alignment_text(",000"), "thousand")
        self.assertEqual(_alignment_text("14,000"), "fourteen thousand")


if __name__ == "__main__":
    unittest.main()



def test_sentence_case_preserves_speech_and_names():
    from dataclasses import replace
    from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_sentence_case
    texts = ["i'd", "ask", "Dr.", "smith", "about", "iPhone.", "and", "i", "agree!", "we", "use", "U.S.A.", "labels"]
    words = [Word(text, i * .2, i * .2 + .15, speaker_id="a") for i, text in enumerate(texts)]
    result = normalize_sentence_case(words)
    assert [w.text for w in result] == ["I'd", "ask", "Dr.", "smith", "about", "iPhone.", "And", "I", "agree!", "We", "use", "U.S.A.", "labels"]
    assert [replace(w, text=old.text) for w, old in zip(result, words)] == words
    assert words[0].text == "i'd"
    turn = normalize_sentence_case([Word("hello", 0, .2, speaker_id="a"), Word("thanks", .2, .4, speaker_id="b")])
    assert [w.text for w in turn] == ["Hello", "Thanks"]


def test_numeric_and_acronym_normalization_cannot_cross_speakers():
    from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_numeric_words
    words = [Word("G", 0, .1, speaker_id="a"), Word("P", .1, .2, speaker_id="b"), Word("U", .2, .3, speaker_id="b")]
    assert normalize_transcript_words(words) == words
    numbers = [Word("1,", 0, .1, speaker_id="a"), Word("000", .1, .2, speaker_id="b")]
    assert normalize_numeric_words(numbers) == numbers


def test_unpunctuated_lyrics_end_each_capitalized_line():
    from magic_hour_subtitles._2_speech.transcript_normalizer import punctuate_lyric_lines
    text = ("Remember me Though I have to say goodbye Remember me Don't let it make you cry "
            "For even if I'm far away I hold you in my heart").split()
    words = [Word(t, i * .3, i * .3 + .25) for i, t in enumerate(text)]
    result = " ".join(w.text for w in punctuate_lyric_lines(words))
    assert result == ("Remember me. Though I have to say goodbye. Remember me. Don't let it make you cry. "
                      "For even if I'm far away I hold you in my heart.")
    assert [(w.start, w.end) for w in punctuate_lyric_lines(words)] == [(w.start, w.end) for w in words]


def test_partly_punctuated_lyrics_still_end_each_capitalized_line():
    # Kaiju No. 8 ending ("Nobody", OneRepublic): chant commas and one
    # hallucinated sentence put it over the punctuation share of the first
    # gate, but everyday words still open unpunctuated lines.
    from magic_hour_subtitles._2_speech.transcript_normalizer import is_lyric_transcript, punctuate_lyric_lines
    text = ("Nobody got you the way I do Whatever demons you're fighting through "
            "When you need somebody to turn to Nobody, nobody, nobody Got you the way I do "
            "We'll be right back.").split()
    words = [Word(t, i * .3, i * .3 + .25) for i, t in enumerate(text)]
    assert is_lyric_transcript(words)
    result = " ".join(w.text for w in punctuate_lyric_lines(words))
    assert result == ("Nobody got you the way I do. Whatever demons you're fighting through. "
                      "When you need somebody to turn to. Nobody, nobody, nobody. Got you the way I do. "
                      "We'll be right back.")


def test_names_in_lightly_punctuated_speech_are_not_lyric_lines():
    from magic_hour_subtitles._2_speech.transcript_normalizer import is_lyric_transcript
    text = ("So I met Tom and Jerry at Netflix in London on Monday and we talked about Apple "
            "and Google for an hour, then we went to Paris with Emma and the On Purpose team.").split()
    words = [Word(t, i * .3, i * .3 + .25) for i, t in enumerate(text)]
    assert not is_lyric_transcript(words)


def test_punctuated_speech_is_not_treated_as_lyrics():
    from magic_hour_subtitles._2_speech.transcript_normalizer import punctuate_lyric_lines
    text = ("If things don't work out, you can always come home. And come back a failure? "
            "My name's Kiki, and I'm a witch. Do you think you can deliver this by tonight?").split()
    words = [Word(t, i * .3, i * .3 + .25) for i, t in enumerate(text)]
    assert punctuate_lyric_lines(words) == words
