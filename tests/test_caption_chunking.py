"""Tests for caption chunking: the greedy chunker, clause-character blocks,
speaker separation and shot-boundary utterance splitting."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from magic_hour_subtitles.core.models import Word
from magic_hour_subtitles._2_speech.caption_chunker import chunk_words, refine_phrase_boundaries


def _tom_holland_words() -> list[Word]:
    """Load the tracked deterministic transcript fixture."""
    data = json.loads((Path(__file__).parent / "fixtures" / "tom_holland_words.json").read_text(encoding="utf-8"))
    return [Word(**item) for item in data]


class TestGreedyChunkerCoverage(unittest.TestCase):
    """The greedy chunker and phrase polish keep every word, in order."""

    def test_chunk_words_still_works(self):
        words = _tom_holland_words()
        # Should not raise and should cover all words
        captions = chunk_words(words, phrase_polish=True)
        self.assertGreater(len(captions), 0)
        all_texts = [w.text for c in captions for w in c.words]
        expected = [w.text for w in words]
        self.assertEqual(all_texts, expected)

    def test_refine_phrase_boundaries_still_works(self):
        words = _tom_holland_words()
        captions = chunk_words(words, phrase_polish=True)
        refined = refine_phrase_boundaries(captions, portrait=False)
        all_texts = [w.text for c in refined for w in c.words]
        expected = [w.text for w in words]
        self.assertEqual(all_texts, expected)


class SpeakerSeparationTests(unittest.TestCase):
    def test_dialogue_marker_splits_speakers(self):
        # Speaker 1: "Yeah" -> Speaker 2: "- What happened?"
        words = [
            Word("Yeah", start=1.0, end=1.3),
            Word("-", start=1.5, end=1.55),
            Word("What", start=1.56, end=1.8),
            Word("happened?", start=1.85, end=2.3),
        ]
        captions = chunk_words(words)
        self.assertGreaterEqual(len(captions), 2)
        self.assertEqual(captions[0].words[0].text, "Yeah")
        self.assertEqual(captions[1].words[0].text, "-")

    def test_conversational_pause_with_capitalization_splits_speakers(self):
        # Speaker 1: "I agree" -> Pause 0.35s -> Speaker 2: "Are you sure"
        words = [
            Word("I", start=1.0, end=1.2),
            Word("agree", start=1.25, end=1.6),
            Word("Are", start=1.95, end=2.2),  # 0.35s pause + capital
            Word("you", start=2.25, end=2.4),
            Word("sure?", start=2.45, end=2.8),
        ]
        captions = chunk_words(words)
        self.assertEqual(len(captions), 2)
        texts = [c.text for c in captions]
        self.assertEqual(texts[0], "I agree")
        self.assertEqual(texts[1], "Are you sure?")
        for t in texts:
            self.assertNotIn("agree Are", t)


def test_speaker_boundary_survives_all_chunkers_and_micro_merges():
    from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks, merge_micro_captions
    words = [Word("hello", 0, .2, speaker_id="a"), Word("there", .2, .4, speaker_id="a"),
             Word("thanks", .4, .6, speaker_id="b"), Word("friend", .6, .8, speaker_id="b")]
    for chunker in (chunk_words, lambda w: chunk_clause_char_blocks(w, min_chars=20, max_chars=40)):
        captions = chunker(words)
        captions = merge_micro_captions(captions, line_count=lambda c: 1, max_lines=2)
        assert [w for c in captions for w in c.words] == words
        assert all(len({w.speaker_id for w in c.words}) == 1 for c in captions)


def test_shot_boundary_partitions_words_before_caption_merging():
    from magic_hour_subtitles._2_speech.chunking_rules import split_utterances
    words = [Word("hello", .1, .5), Word("there", .5, 1.0), Word("thank", 1.0, 1.5), Word("you", 1.5, 2.0)]
    groups = split_utterances(words, [1.0])
    assert groups == [words[:2], words[2:]]
    assert split_utterances(words) == [words]


def test_cut_does_not_leave_an_unreadably_short_sentence_fragment():
    from magic_hour_subtitles._2_speech.chunking_rules import split_utterances
    # Trailer edit: "But / then I / start feeling like" across two quick cuts.
    words = [Word("But", 27.96, 28.43), Word("then", 28.48, 28.59), Word("I", 28.64, 28.73),
             Word("start", 28.93, 29.2), Word("feeling", 29.2, 29.45), Word("like", 29.45, 29.68)]
    assert split_utterances(words, [28.45, 28.9]) == [words]


def test_cut_after_a_finished_sentence_always_splits():
    from magic_hour_subtitles._2_speech.chunking_rules import split_utterances
    words = [Word("Hey!", 27.14, 27.32), Word("But", 27.96, 28.43), Word("then", 28.48, 29.1)]
    assert split_utterances(words, [27.5]) == [words[:1], words[1:]]


def test_scene_cut_inside_early_word_does_not_attach_it_to_previous_speaker():
    from magic_hour_subtitles._2_speech.chunking_rules import split_utterances
    words = [Word("to", -.3, -.1), Word("them", .38, .57), Word("I'd", .60, 1.13), Word("say", 1.14, 1.66)]
    assert split_utterances(words, [.85]) == [words[:2], words[2:]]


def test_clause_char_blocks_do_not_strand_the_last_word():
    from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks
    words = [Word(t, i * .4, i * .4 + .35) for i, t in enumerate("Though I have to say goodbye.".split())]
    blocks = chunk_clause_char_blocks(words, min_chars=0, max_chars=26)
    assert len(blocks) == 2 and len(blocks[-1].words) > 1
    assert [w for b in blocks for w in b.words] == words


def test_template_minimum_block_joins_within_a_sentence_only():
    from magic_hour_subtitles._2_speech.caption_chunker import _merge_flashing_clause_blocks
    from magic_hour_subtitles.core.models import Caption
    words = [Word("I", 0., .2), Word("can't", .2, .5), Word("read", .55, .8), Word("a", .8, .9),
             Word("lot.", .9, 1.3), Word("So", 1.6, 1.8), Word("I", 1.8, 2.)]
    blocks = [Caption(words[:2]), Caption(words[2:5]), Caption(words[5:])]
    merged = _merge_flashing_clause_blocks(blocks, 30, min_seconds=.8, keep_sentences=True)
    assert [[w.text for w in c.words] for c in merged] == [["I", "can't", "read", "a", "lot."], ["So", "I"]]
    # The shared default keeps both short blocks.
    assert len(_merge_flashing_clause_blocks(blocks, 30)) == 3


def test_unknown_word_cannot_bridge_two_known_speakers():
    from magic_hour_subtitles._2_speech.chunking_rules import split_utterances
    from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks, merge_micro_captions
    words = [Word(t, i*.15, (i+1)*.15, speaker_id=v) for i, (t, v) in enumerate(
        [('hello', 'a'), ('there', 'a'), ('um', None), ('thanks', 'b'), ('friend', 'b')])]
    assert split_utterances(words) == [words[:3], words[3:]]
    for chunker in (chunk_words, lambda w: chunk_clause_char_blocks(w, min_chars=20, max_chars=40)):
        captions = merge_micro_captions(chunker(words), line_count=lambda c: 1)
        assert [w for c in captions for w in c.words] == words
        assert all(len({w.speaker_id for w in c.words if w.speaker_id is not None}) <= 1 for c in captions)


def test_phrase_repairs_do_not_move_words_to_another_speaker():
    from magic_hour_subtitles.core.models import Caption
    from magic_hour_subtitles._2_speech.caption_chunker import refine_phrase_boundaries, release_hanging_words
    words = [Word(t, i*.2, (i+1)*.2, speaker_id=v) for i, (t, v) in enumerate(
        [('I', 'a'), ('meant', 'a'), ('to', 'a'), ('see', 'b'), ('you', 'b')])]
    captions = [Caption(words[:3]), Caption(words[3:])]
    assert refine_phrase_boundaries(captions, portrait=False) == captions
    assert release_hanging_words(captions, line_count=lambda c: 1, max_lines=2, max_words=8) == captions


def test_flash_guard_does_not_merge_backwards_across_a_speaker_turn():
    from magic_hour_subtitles.core.models import Caption
    from magic_hour_subtitles._2_speech.caption_chunker import _merge_flashing_clause_blocks
    words = [Word('hi', 0., .2, speaker_id='a'), Word('no', .2, .3, speaker_id='b'),
             Word('absolutely', .3, .8, speaker_id='b')]
    result = _merge_flashing_clause_blocks([Caption([w]) for w in words], 8)
    assert [w for c in result for w in c.words] == words
    assert all(len({w.speaker_id for w in c.words}) == 1 for c in result)


def test_speaker_identity_survives_chunking_and_repairs_with_unknown_labels():
    import random
    from magic_hour_subtitles._2_speech.chunking_rules import split_utterances
    from magic_hour_subtitles._2_speech.caption_chunker import (
        _merge_flashing_clause_blocks, chunk_clause_char_blocks, merge_micro_captions,
        refine_phrase_boundaries, release_hanging_words)
    rng = random.Random(7)
    for _ in range(40):
        words = [Word(rng.choice(['hello', 'there', 'to', 'and', 'see', 'you']), i*.12, (i+1)*.12,
                      speaker_id=rng.choice(['a', 'a', 'b', None, None])) for i in range(24)]
        original = [(w.text, w.start, w.end, w.speaker_id) for w in words]
        groups = split_utterances(words, [1., 1.8])
        assert [w for group in groups for w in group] == words
        assert all(len({w.speaker_id for w in group if w.speaker_id is not None}) <= 1 for group in groups)
        for chunker in (chunk_words, lambda ws: chunk_clause_char_blocks(ws, min_chars=6, max_chars=26)):
            captions = chunker(words)
            steps = [lambda cs: merge_micro_captions(cs, line_count=lambda c: 1),
                     lambda cs: _merge_flashing_clause_blocks(cs, 26),
                     lambda cs: refine_phrase_boundaries(cs, portrait=False),
                     lambda cs: release_hanging_words(cs, line_count=lambda c: 1, max_lines=2, max_words=8)]
            for step in steps:
                captions = step(captions)
                assert [(w.text, w.start, w.end, w.speaker_id) for c in captions for w in c.words] == original
                assert all(len({w.speaker_id for w in c.words if w.speaker_id is not None}) <= 1 for c in captions)
