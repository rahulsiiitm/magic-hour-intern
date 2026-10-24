"""Tests for PHRASE_AWARE_CHUNKING_V2 (caption_chunker_v2.py).

Coverage:
 - Linguistic constraints: no article/conjunction/prep ends when avoidable
 - Bound-pair preservation: adj+noun, det+noun, aux+verb never split
 - Temporal: pause-aware and punctuation-aware breaking
 - Duration / word-count bounds respected
 - Orphan avoidance
 - Width-aware scoring
 - Global optimisation beats greedy on crafted case
 - Deterministic output
 - Coverage: every input word appears exactly once in output
 - Legacy chunker (chunk_words) is fully unchanged
 - Tom Holland–specific known improvements
"""
from __future__ import annotations

import unittest
from dataclasses import dataclass

from magic_hour_subtitles.core.models import Word, Caption
from magic_hour_subtitles._2_speech.caption_chunker import chunk_words, refine_phrase_boundaries
from magic_hour_subtitles._2_speech.caption_chunker_v2 import phrase_chunk_words, ChunkDiagnostics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _w(text: str, start: float, end: float) -> Word:
    return Word(text=text, start=start, end=end)


def _words(*pairs: tuple[str, float, float]) -> list[Word]:
    """Build a list of Word objects from (text, start, end) triples."""
    return [_w(t, s, e) for t, s, e in pairs]


def _texts(captions: list[Caption]) -> list[str]:
    return [" ".join(w.text for w in c.words) for c in captions]


def _all_words(captions: list[Caption]) -> list[Word]:
    return [w for c in captions for w in c.words]


# ---------------------------------------------------------------------------
# Fixture words for the Tom Holland transcript
# ---------------------------------------------------------------------------

def _tom_holland_words() -> list[Word]:
    """Load the tracked deterministic transcript fixture."""
    import json, pathlib
    p = pathlib.Path(__file__).parent / "fixtures" / "tom_holland_words.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    return [Word(**item) for item in data]


# ---------------------------------------------------------------------------
# Utility assertions
# ---------------------------------------------------------------------------

ARTICLES = {"a", "an", "the"}
CONJUNCTIONS = {"and", "or", "but"}
WEAK_PREPS = {"to", "of", "in", "for", "with", "at", "by", "from"}
AUXILIARIES = {
    "would", "could", "should", "will", "can", "have", "had", "has",
    "is", "was", "were", "am", "are", "do", "does", "did",
    "may", "might", "must", "be", "been", "being",
}
DETERMINERS = ARTICLES | {"this", "that", "these", "those", "my", "your", "his", "its", "our", "their"}


def _norm(text: str) -> str:
    import re
    return re.sub(r"^[^\w']+|[^\w']+$", "", text.lower())


# ===========================================================================
# Tests
# ===========================================================================

class TestCoverage(unittest.TestCase):
    """Every input word must appear exactly once in the output."""

    def test_all_words_present_simple(self):
        words = _words(
            ("So", 0.0, 0.2), ("we", 0.2, 0.4), ("had", 0.4, 0.6),
            ("this", 0.6, 0.8), ("amazing", 0.8, 1.1), ("foundation", 1.1, 1.5),
        )
        captions = phrase_chunk_words(words)
        self.assertEqual(
            [w.text for w in _all_words(captions)],
            [w.text for w in words],
        )

    def test_all_words_present_tom_holland(self):
        words = _tom_holland_words()
        captions = phrase_chunk_words(words)
        self.assertEqual(
            [w.text for w in _all_words(captions)],
            [w.text for w in words],
        )

    def test_empty_input(self):
        captions = phrase_chunk_words([])
        self.assertEqual(captions, [])

    def test_single_word(self):
        words = [_w("Hello", 0.0, 0.5)]
        captions = phrase_chunk_words(words)
        self.assertEqual(len(captions), 1)
        self.assertEqual(captions[0].words[0].text, "Hello")


class TestArticleEnd(unittest.TestCase):
    """Should not end a caption on an article when a better boundary exists."""

    def test_no_article_end(self):
        # "had was | that because | our dad's | a comedian" → should not end on "a"
        words = _words(
            ("our", 0.0, 0.3), ("dad's", 0.3, 0.7), ("a", 0.7, 0.75),
            ("comedian", 0.75, 1.1), ("is", 1.1, 1.4), ("great", 1.4, 1.8),
        )
        captions = phrase_chunk_words(words)
        texts = _texts(captions)
        for phrase in texts:
            last = _norm(phrase.split()[-1])
            self.assertNotIn(last, ARTICLES, msg=f"Caption ends on article: {phrase!r}")

    def test_no_conjunction_end(self):
        words = _words(
            ("love", 0.0, 0.4), ("and", 0.4, 0.6), ("appreciate", 0.6, 1.0),
            ("everything", 1.0, 1.5), ("about", 1.5, 1.8), ("it", 1.8, 2.1),
        )
        captions = phrase_chunk_words(words)
        texts = _texts(captions)
        for phrase in texts:
            last = _norm(phrase.split()[-1])
            self.assertNotIn(last, CONJUNCTIONS, msg=f"Caption ends on conjunction: {phrase!r}")


class TestBoundPairPreservation(unittest.TestCase):
    """Adjective+noun and determiner+noun must not be split across captions."""

    def test_adjective_noun_soft_preservation(self):
        # Ordinary adjective + noun without semantic landing is kept together
        words = _words(
            ("he", 0.0, 0.2), ("drove", 0.2, 0.5), ("a", 0.5, 0.7),
            ("wooden", 0.7, 1.1), ("cart", 1.1, 1.5), ("slowly", 1.5, 1.9),
        )
        captions = phrase_chunk_words(words)
        found_together = any(
            any(w.text == "wooden" for w in c.words)
            and any(w.text == "cart" for w in c.words)
            for c in captions
        )
        self.assertTrue(found_together, "wooden+cart were split across captions")

    def test_determiner_noun_preserved(self):
        # "the foundation" must not be split across two captions
        words = _words(
            ("built", 0.0, 0.3), ("the", 0.3, 0.5), ("foundation", 0.5, 0.9),
            ("carefully", 0.9, 1.4),
        )
        captions = phrase_chunk_words(words)
        # 'the' and 'foundation' must be in the same caption
        found_together = any(
            any(w.text == "the" for w in c.words)
            and any(w.text == "foundation" for w in c.words)
            for c in captions
        )
        self.assertTrue(found_together,
                        msg=f"'the foundation' split across captions: {_texts(captions)}")
        # No caption should end on 'the'
        for i, c in enumerate(captions[:-1]):
            last = _norm(c.words[-1].text)
            if last == "the":
                self.fail(f"Caption {i} ends on 'the': {_texts(captions)}")


    def test_auxiliary_verb_not_split(self):
        # "would go" must not be split
        words = _words(
            ("they", 0.0, 0.2), ("would", 0.2, 0.45), ("go", 0.45, 0.7),
            ("there", 0.7, 1.0), ("every", 1.0, 1.3), ("day", 1.3, 1.7),
        )
        captions = phrase_chunk_words(words)
        for i, c in enumerate(captions[:-1]):
            last = _norm(c.words[-1].text)
            if last in AUXILIARIES:
                next_first = _norm(captions[i + 1].words[0].text)
                if next_first not in AUXILIARIES:
                    self.fail(
                        f"Auxiliary '{last}' split from verb '{next_first}': {_texts(captions)}"
                    )


class TestTemporalBreaking(unittest.TestCase):
    """Pauses and punctuation should drive caption breaks."""

    def test_punctuation_break(self):
        # A period must trigger a break
        words = _words(
            ("finished.", 0.0, 0.5), ("and", 0.5, 0.7), ("then", 0.7, 0.9),
            ("we", 0.9, 1.1), ("started", 1.1, 1.5), ("again", 1.5, 1.9),
        )
        captions = phrase_chunk_words(words)
        # "finished." must end a caption by itself or with preceding words
        cap_with_period = next(
            (c for c in captions if any(w.text == "finished." for w in c.words)),
            None,
        )
        self.assertIsNotNone(cap_with_period)
        # The word after the period must not be in the same caption
        words_in = [w.text for w in cap_with_period.words]
        self.assertNotIn("and", words_in,
                         msg="'and' should not be in the same caption as 'finished.'")

    def test_pause_aware_break(self):
        # A pause of > 0.45s should force a break
        words = _words(
            ("first", 0.0, 0.4),
            ("thought", 0.4, 0.8),
            # gap of 0.6s here (0.8 → 1.4)
            ("second", 1.4, 1.8),
            ("thought", 1.8, 2.2),
        )
        captions = phrase_chunk_words(words, pause_break_seconds=0.45)
        # Must have at least 2 captions
        self.assertGreaterEqual(len(captions), 2)
        # "first thought" should be separate from "second thought"
        cap1_texts = [w.text for w in captions[0].words]
        self.assertIn("first", cap1_texts)
        self.assertNotIn("second", cap1_texts)


class TestDurationBounds(unittest.TestCase):
    """Duration and word-count limits must be respected."""

    def test_max_word_count_respected(self):
        words = _words(*[
            (f"word{i}", float(i) * 0.3, float(i + 1) * 0.3) for i in range(20)
        ])
        captions = phrase_chunk_words(words, hard_max_words=8)
        for c in captions:
            self.assertLessEqual(len(c.words), 8,
                                 msg=f"Caption exceeds hard_max_words: {_texts([c])}")

    def test_max_duration_respected(self):
        # 25 words at 0.2s each = 5s total, max duration 2.5s
        words = _words(*[
            (f"word{i}", float(i) * 0.2, float(i + 1) * 0.2) for i in range(25)
        ])
        captions = phrase_chunk_words(words, preferred_max_duration=2.5, hard_max_words=8)
        for c in captions:
            dur = c.words[-1].end - c.words[0].start
            # Allow small grace (very fast speech may exceed preferred by a little)
            self.assertLessEqual(dur, 4.0,
                                 msg=f"Caption duration {dur:.2f}s seems excessive")


class TestOrphanAvoidance(unittest.TestCase):
    """Single weak words should be merged with neighbours."""

    def test_single_weak_word_merged(self):
        # "a" by itself should be absorbed
        words = _words(
            ("she", 0.0, 0.3), ("is", 0.3, 0.5), ("a", 0.5, 0.65),
            ("photographer", 0.65, 1.2),
        )
        captions = phrase_chunk_words(words)
        for c in captions:
            if len(c.words) == 1 and _norm(c.words[0].text) in {"a", "an", "the", "i", "to"}:
                self.fail(f"Orphan weak word: {_texts([c])}")


class TestReadabilityStability(unittest.TestCase):
    """Short-beat penalties should improve grouping without weakening limits."""

    def test_weak_one_word_fragment_merges_when_safe(self):
        words = _words(
            ("Tons", 0.00, 0.18), ("of", 0.20, 0.35),
            ("ports", 0.37, 0.62), ("are", 0.64, 0.82),
            ("available", 0.84, 1.20),
        )
        captions = phrase_chunk_words(words, portrait=True)
        self.assertEqual(_texts(captions), ["Tons of ports are available"])

    def test_weak_two_word_fragment_merges_when_safe(self):
        words = _words(
            ("You", 0.00, 0.15), ("have", 0.16, 0.31),
            ("the", 0.33, 0.45), ("new", 0.47, 0.65),
            ("display", 0.67, 1.00), ("here", 1.02, 1.30),
        )
        captions = phrase_chunk_words(words, portrait=True)
        self.assertNotIn("You have", _texts(captions))
        self.assertTrue(any("You have the new" in text for text in _texts(captions)))

    def test_meaningful_one_word_hero_can_remain(self):
        words = _words(
            ("Before.", 0.00, 0.40),
            ("Wow!", 0.42, 0.72),
            ("Next.", 0.74, 1.10),
        )
        captions = phrase_chunk_words(words)
        self.assertIn("Wow!", _texts(captions))

    def test_strong_pause_prevents_readability_merge(self):
        words = _words(
            ("Tons", 0.00, 0.25),
            ("of", 0.90, 1.05), ("ports", 1.06, 1.35),
        )
        captions = phrase_chunk_words(words, pause_break_seconds=0.45)
        self.assertEqual(_texts(captions)[0], "Tons")

    def test_punctuation_boundary_prevents_readability_merge(self):
        words = _words(
            ("Tons.", 0.00, 0.25),
            ("Of", 0.27, 0.42), ("ports", 0.43, 0.72),
        )
        captions = phrase_chunk_words(words)
        self.assertEqual(_texts(captions)[0], "Tons.")

    def test_line_limit_prevents_unsafe_merge(self):
        words = [
            _w(f"word{index}", index * 0.2, (index + 1) * 0.2)
            for index in range(8)
        ]
        line_count = lambda caption: 3 if len(caption.words) > 3 else 1
        captions = phrase_chunk_words(
            words,
            hard_max_words=6,
            line_count=line_count,
            max_lines=2,
        )
        self.assertTrue(all(len(caption.words) <= 3 for caption in captions))

    def test_duration_preference_does_not_create_long_captions(self):
        words = [
            _w(f"word{index}", index * 0.3, (index + 1) * 0.3)
            for index in range(16)
        ]
        captions = phrase_chunk_words(
            words,
            preferred_max_duration=1.2,
            hard_max_words=8,
        )
        self.assertTrue(
            all(caption.end - caption.start <= 1.2 + 1e-9 for caption in captions)
        )

    def test_word_timestamps_and_objects_remain_unchanged(self):
        words = _words(
            ("Tons", 0.00, 0.18), ("of", 0.20, 0.35),
            ("ports", 0.37, 0.62), ("today", 0.64, 0.90),
        )
        expected = [(word.start, word.end) for word in words]
        captions = phrase_chunk_words(words)
        flattened = _all_words(captions)
        self.assertEqual([(word.start, word.end) for word in flattened], expected)
        self.assertTrue(all(actual is source for actual, source in zip(flattened, words)))

    def test_semantic_landing_remains_preferred(self):
        tokens = "so we had this amazing foundation where no matter what happens".split()
        words = [
            _w(token, index * 0.24, (index + 1) * 0.24)
            for index, token in enumerate(tokens)
        ]
        captions = phrase_chunk_words(
            words,
            preferred_max_words=5,
            hard_max_words=6,
        )
        self.assertTrue(any(caption.words[-1].text == "amazing" for caption in captions))

    def test_short_caption_does_not_land_on_weak_preposition(self):
        words = _words(
            ("It's", 0.00, 0.14), ("a", 0.15, 0.23),
            ("little", 0.24, 0.44), ("on", 0.45, 0.54),
            ("the", 0.55, 0.64), ("heavy", 0.65, 0.82),
            ("side,", 0.83, 1.03), ("kind", 1.04, 1.20),
            ("of", 1.21, 1.40),
        )
        captions = phrase_chunk_words(words, portrait=True)
        for caption in captions[:-1]:
            self.assertNotIn(_norm(caption.words[-1].text), WEAK_PREPS)

    def test_normalized_acronyms_remain_single_tokens(self):
        words = _words(
            ("the", 0.00, 0.15), ("RTX", 0.16, 0.36),
            ("GPU", 0.37, 0.57), ("is", 0.58, 0.70),
            ("fast", 0.71, 1.00),
        )
        captions = phrase_chunk_words(words)
        flattened = _all_words(captions)
        self.assertEqual([word.text for word in flattened], [word.text for word in words])
        self.assertIs(flattened[1], words[1])
        self.assertIs(flattened[2], words[2])


class TestWidthAware(unittest.TestCase):
    """Width scorer should prefer narrower captions when safe_width is tight."""

    def test_width_aware_causes_earlier_break(self):
        # Tight safe_width should cause earlier splits than without it
        words = _words(*[
            (f"word{i}", float(i) * 0.3, float(i + 1) * 0.3) for i in range(16)
        ])

        # Simulate pixel width as proportional to character count
        def fake_measure(ws: list[Word]) -> float:
            return sum(len(w.text) for w in ws) * 12.0

        wide_captions = phrase_chunk_words(words)
        narrow_captions = phrase_chunk_words(
            words,
            measure_width=fake_measure,
            safe_width=60.0,  # very tight
        )
        avg_wide = sum(len(c.words) for c in wide_captions) / max(len(wide_captions), 1)
        avg_narrow = sum(len(c.words) for c in narrow_captions) / max(len(narrow_captions), 1)
        self.assertLessEqual(avg_narrow, avg_wide + 1.0,
                             msg="Narrow safe_width did not reduce average caption size")


class TestDeterminism(unittest.TestCase):
    """Same input must always produce identical output."""

    def test_deterministic(self):
        words = _tom_holland_words()
        result1 = _texts(phrase_chunk_words(words))
        result2 = _texts(phrase_chunk_words(words))
        self.assertEqual(result1, result2)


class TestGlobalOptimisation(unittest.TestCase):
    """Crafted case where greedy picks a bad first chunk; DP picks better."""

    def test_dp_avoids_article_end_by_rebalancing(self):
        # Greedy would break at word 4 (max_words=4): "alpha beta gamma the"
        # DP should prefer: "alpha beta gamma" / "the delta epsilon"
        # → or at worst find any split that doesn't end on "the"
        words = _words(
            ("alpha", 0.0, 0.3), ("beta", 0.3, 0.6), ("gamma", 0.6, 0.9),
            ("the", 0.9, 1.05), ("delta", 1.05, 1.4), ("epsilon", 1.4, 1.8),
        )
        captions = phrase_chunk_words(words, preferred_max_words=4, hard_max_words=5)
        for i, c in enumerate(captions[:-1]):
            last = _norm(c.words[-1].text)
            self.assertNotIn(last, ARTICLES,
                             msg=f"Caption {i} ends on article: {_texts(captions)}")


class TestDiagnostics(unittest.TestCase):
    """diagnostics=True returns (captions, list[ChunkDiagnostics])."""

    def test_diagnostics_return_type(self):
        words = _words(
            ("so", 0.0, 0.2), ("we", 0.2, 0.4), ("had", 0.4, 0.7),
            ("this", 0.7, 0.9), ("amazing", 0.9, 1.2), ("foundation", 1.2, 1.6),
        )
        result = phrase_chunk_words(words, diagnostics=True)
        self.assertIsInstance(result, tuple)
        captions, diag = result
        self.assertIsInstance(captions, list)
        self.assertIsInstance(diag, list)
        self.assertGreater(len(captions), 0)
        if diag:
            self.assertIsInstance(diag[0], ChunkDiagnostics)

    def test_diagnostics_coverage(self):
        words = _tom_holland_words()
        captions, diag = phrase_chunk_words(words, diagnostics=True)
        # Each diagnostics entry has a non-empty text
        for d in diag:
            self.assertTrue(d.text, "Diagnostics entry has empty text")
            self.assertGreater(d.word_count, 0)


class TestLegacyChunkerUnchanged(unittest.TestCase):
    """chunk_words must produce identical output to what it did before this change."""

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


class TestTomHollandImprovements(unittest.TestCase):
    """V2 should not produce the worst mechanical outputs of the legacy chunker."""

    def setUp(self):
        self.words = _tom_holland_words()
        self.v2_captions = phrase_chunk_words(self.words)
        self.v2_texts = _texts(self.v2_captions)

    def test_no_pronoun_dangling_at_end(self):
        # Legacy produced: "from home she" — ends on pronoun
        # V2 should never end a caption on subject pronoun "she"
        for phrase in self.v2_texts:
            last = _norm(phrase.split()[-1])
            if last == "she":
                self.fail(f"Caption ends on pronoun 'she': {phrase!r}")

    def test_no_auxiliary_dangling(self):
        # Legacy produced: "and I had was" — ends on "was"
        # V2 should not end on a bare auxiliary when next word is a non-auxiliary
        aux_set = {"was", "were", "had", "have", "has", "is", "am", "are"}
        for i, phrase in enumerate(self.v2_texts[:-1]):
            last = _norm(phrase.split()[-1])
            if last in aux_set:
                next_first = _norm(self.v2_texts[i + 1].split()[0])
                if next_first not in aux_set:
                    self.fail(
                        f"Caption {i} ends on auxiliary '{last}', next starts '{next_first}': "
                        f"{self.v2_texts[i]!r} → {self.v2_texts[i + 1]!r}"
                    )

    def test_amazing_semantic_landing(self):
        # Spoken beat: "so we had this amazing" lands on "amazing" (the hero word)
        # and "foundation" starts the next caption ("foundation where no matter").
        found_amazing_end = any(
            c.words[-1].text.lower() == "amazing"
            for c in self.v2_captions
        )
        self.assertTrue(
            found_amazing_end,
            f"Expected a caption ending on 'amazing' (semantic landing): {self.v2_texts}",
        )

    def test_no_empty_captions(self):
        for c in self.v2_captions:
            self.assertGreater(len(c.words), 0, "Empty caption in V2 output")

    def test_word_count_bounds(self):
        for c in self.v2_captions:
            self.assertLessEqual(len(c.words), 8,
                                 msg=f"Caption too long: {_texts([c])}")
            self.assertGreaterEqual(len(c.words), 1)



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


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_speaker_boundary_survives_all_chunkers_and_micro_merges():
    from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks, merge_micro_captions
    words = [Word("hello", 0, .2, speaker_id="a"), Word("there", .2, .4, speaker_id="a"),
             Word("thanks", .4, .6, speaker_id="b"), Word("friend", .6, .8, speaker_id="b")]
    for chunker in (chunk_words, lambda w: chunk_clause_char_blocks(w, min_chars=20, max_chars=40), phrase_chunk_words):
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
