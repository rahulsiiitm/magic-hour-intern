import sys
import unittest
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles.content_classification import GenreCandidate, VideoGenre
from magic_hour_subtitles.visual_genre import VISUAL_DESCRIPTIONS as PROD_DESCRIPTIONS
from scripts.visual_prompt_v2_experiment import VISUAL_DESCRIPTIONS_V2, gate_candidates


class TestVisualPromptV2Isolation(unittest.TestCase):
    def test_v2_covers_all_video_genres(self):
        expected_genres = {genre for genre in VideoGenre if genre is not VideoGenre.UNKNOWN}
        self.assertEqual(set(VISUAL_DESCRIPTIONS_V2.keys()), expected_genres)
        self.assertEqual(len(VISUAL_DESCRIPTIONS_V2), len(expected_genres))

    def test_v2_prompts_are_non_empty_and_unique(self):
        for genre, prompt in VISUAL_DESCRIPTIONS_V2.items():
            self.assertIsInstance(prompt, str)
            self.assertTrue(len(prompt.strip()) > 10, f"Prompt for {genre} is too short")
        self.assertEqual(len(set(VISUAL_DESCRIPTIONS_V2.values())), len(VISUAL_DESCRIPTIONS_V2))

    def test_production_prompts_remain_unchanged(self):
        # Verify production descriptions remain exactly 27 entries and untouched
        self.assertEqual(len(PROD_DESCRIPTIONS), 27)
        self.assertEqual(
            PROD_DESCRIPTIONS[VideoGenre.MEME],
            "internet meme images with reaction text overlays"
        )
        self.assertEqual(
            PROD_DESCRIPTIONS[VideoGenre.COMEDY],
            "people performing humorous situations and exaggerated reactions"
        )
        self.assertEqual(
            PROD_DESCRIPTIONS[VideoGenre.INTERVIEW],
            "an interviewer and guest sitting opposite each other"
        )
        # Verify V2 is different from production for key targeted genres
        self.assertNotEqual(
            VISUAL_DESCRIPTIONS_V2[VideoGenre.MEME],
            PROD_DESCRIPTIONS[VideoGenre.MEME]
        )
        self.assertNotEqual(
            VISUAL_DESCRIPTIONS_V2[VideoGenre.COMEDY],
            PROD_DESCRIPTIONS[VideoGenre.COMEDY]
        )

    def test_gate_candidates_logic(self):
        cands = [
            GenreCandidate(VideoGenre.TUTORIAL, 0.62),
            GenreCandidate(VideoGenre.HOW_TO, 0.61),
        ]
        # Margin 0.010 >= 0.005, score 0.62 >= 0.60 -> Accepted
        pred = gate_candidates(cands, 5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred.genre, VideoGenre.TUTORIAL)
        self.assertEqual(pred.confidence, 0.62)

        # Margin 0.002 < 0.005 -> Gated to UNKNOWN
        cands_close = [
            GenreCandidate(VideoGenre.TUTORIAL, 0.620),
            GenreCandidate(VideoGenre.HOW_TO, 0.619),
        ]
        pred_gated = gate_candidates(cands_close, 5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred_gated.genre, VideoGenre.UNKNOWN)
        self.assertEqual(pred_gated.confidence, 0.59)


if __name__ == "__main__":
    unittest.main()
