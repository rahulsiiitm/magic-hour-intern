"""Deterministic tests for prompt orthogonality experiment isolation and contract.

Verifies:
- Production VISUAL_DESCRIPTIONS remain untouched
- Visual Prompt V2 base mapping remains untouched
- Only intended experimental genres differ in V2.1 candidates
- Category-aware margin gate algorithm remains unchanged
- Thresholds remain unchanged (min_score=0.60, min_margin=0.005)
- Taxonomy mappings remain unchanged
"""
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles.content_classification import (
    GenreCandidate, VideoGenre, ContentCategory, genre_to_content_category,
)
from magic_hour_subtitles.visual_genre import VISUAL_DESCRIPTIONS as PROD_DESCRIPTIONS
from scripts.visual_prompt_v2_experiment import VISUAL_DESCRIPTIONS_V2
from scripts.category_aware_margin_experiment import gate_category_aware_margin
from scripts.prompt_orthogonality_experiment import (
    CHALLENGE_VARIANTS, SPORTS_VARIANTS, CANDIDATE_CONFIGS, build_candidate_prompt_dict,
)


class TestPromptOrthogonalityExperiment(unittest.TestCase):
    def test_production_prompts_untouched(self):
        """Production VISUAL_DESCRIPTIONS must be exactly preserved."""
        self.assertEqual(len(PROD_DESCRIPTIONS), 27)
        self.assertIn(VideoGenre.SPORTS_HIGHLIGHT, PROD_DESCRIPTIONS)
        self.assertIn(VideoGenre.CHALLENGE, PROD_DESCRIPTIONS)
        # Verify specific production wording has not been mutated
        self.assertEqual(
            PROD_DESCRIPTIONS[VideoGenre.SPORTS_HIGHLIGHT],
            "athletes competing on a sports field or court with scoreboards",
        )
        self.assertEqual(
            PROD_DESCRIPTIONS[VideoGenre.CHALLENGE],
            "people attempting an entertainment challenge or contest",
        )

    def test_v2_baseline_prompts_untouched(self):
        """V2 baseline prompts must be exactly preserved."""
        self.assertEqual(len(VISUAL_DESCRIPTIONS_V2), 27)
        self.assertEqual(
            VISUAL_DESCRIPTIONS_V2[VideoGenre.SPORTS_HIGHLIGHT],
            "athletes competing in an active sports match or athletic game with scoreboards",
        )
        self.assertEqual(
            VISUAL_DESCRIPTIONS_V2[VideoGenre.CHALLENGE],
            "people participating in an entertaining physical stunt, contest, or competitive viral challenge",
        )

    def test_only_intended_genres_differ_in_v2_1(self):
        """Every V2.1 candidate must differ from V2 ONLY on challenge and/or sports-highlight."""
        allowed_mutations = {VideoGenre.CHALLENGE, VideoGenre.SPORTS_HIGHLIGHT}
        
        for cfg_name, cfg in CANDIDATE_CONFIGS.items():
            prompts = build_candidate_prompt_dict(cfg["sports"], cfg["challenge"])
            self.assertEqual(len(prompts), 27)
            
            diff_genres = {
                genre for genre, text in prompts.items()
                if text != VISUAL_DESCRIPTIONS_V2[genre]
            }
            
            self.assertTrue(
                diff_genres.issubset(allowed_mutations),
                f"Config {cfg_name} mutated unauthorized genres: {diff_genres - allowed_mutations}",
            )
            
            # All 25 other genres must match character-for-character
            for genre in VideoGenre:
                if genre not in allowed_mutations and genre in VISUAL_DESCRIPTIONS_V2:
                    self.assertEqual(
                        prompts[genre],
                        VISUAL_DESCRIPTIONS_V2[genre],
                        f"Config {cfg_name} altered genre {genre.value}",
                    )

    def test_category_aware_margin_gate_contract(self):
        """Category-aware gate contract: competitor must be from different category."""
        # Top is sports-highlight (sports), second is fitness-action (sports), third is challenge (social)
        candidates = [
            GenreCandidate(VideoGenre.SPORTS_HIGHLIGHT, 0.6165),
            GenreCandidate(VideoGenre.FITNESS_ACTION, 0.6062),
            GenreCandidate(VideoGenre.CHALLENGE, 0.6044),
        ]
        
        pred = gate_category_aware_margin(candidates, frame_count=5, min_score=0.60, min_margin=0.005)
        self.assertEqual(pred.genre, VideoGenre.SPORTS_HIGHLIGHT)
        self.assertAlmostEqual(pred.confidence, 0.6165)
        # Margin should be computed against challenge (different category), so 0.6165 - 0.6044 = 0.0121
        self.assertIn("visual:margin=0.012", pred.evidence)
        self.assertIn("visual:competitor=challenge:0.604", pred.evidence)

    def test_thresholds_unchanged(self):
        """Thresholds must remain min_score=0.60, min_margin=0.005."""
        # Case failing min_score (< 0.60)
        cands_low = [
            GenreCandidate(VideoGenre.SPORTS_HIGHLIGHT, 0.59),
            GenreCandidate(VideoGenre.CHALLENGE, 0.50),
        ]
        pred_low = gate_category_aware_margin(cands_low, 5)
        self.assertEqual(pred_low.genre, VideoGenre.UNKNOWN)
        
        # Case failing min_margin (< 0.005)
        cands_tight = [
            GenreCandidate(VideoGenre.SPORTS_HIGHLIGHT, 0.610),
            GenreCandidate(VideoGenre.CHALLENGE, 0.608),
        ]
        pred_tight = gate_category_aware_margin(cands_tight, 5)
        self.assertEqual(pred_tight.genre, VideoGenre.UNKNOWN)

    def test_candidate_1_isolation(self):
        """Candidate 1 must change ONLY VideoGenre.CHALLENGE relative to V2."""
        prompts = build_candidate_prompt_dict("S0_v2_baseline", "C1_staged_dare")
        for genre in VideoGenre:
            if genre is VideoGenre.UNKNOWN:
                continue
            if genre is VideoGenre.CHALLENGE:
                self.assertEqual(
                    prompts[genre],
                    CHALLENGE_VARIANTS["C1_staged_dare"],
                )
            else:
                self.assertEqual(
                    prompts[genre],
                    VISUAL_DESCRIPTIONS_V2[genre],
                    f"Genre {genre.value} was altered in Candidate 1",
                )

    def test_final_holdout_untouched(self):
        """Visual manifest must have exactly 0 final-holdout samples."""
        from scripts.evaluate_visual_classification import load_manifest
        manifest = load_manifest("benchmarks/visual_classification_manifest.json")
        final_holdout = [s for s in manifest if s.get("split") == "final-holdout"]
        self.assertEqual(len(final_holdout), 0)

    def test_challenge_validation_samples_in_dev_split(self):
        """Challenge validation samples must be present in dev split with valid video files."""
        from scripts.evaluate_visual_classification import load_manifest, _video_path
        manifest_path = Path("benchmarks/visual_classification_manifest.json")
        manifest = load_manifest(manifest_path)
        challenge_ids = {
            "ice-bucket-challenge-stunt",
            "cinnamon-challenge-dare",
            "mannequin-challenge-freeze",
            "bottle-flip-novelty-challenge",
        }
        found_samples = [s for s in manifest if s["id"] in challenge_ids]
        self.assertEqual(len(found_samples), 4)
        for s in found_samples:
            self.assertEqual(s["split"], "dev")
            self.assertEqual(s["expected_category_value"], ContentCategory.SOCIAL_ENTERTAINMENT)
            self.assertEqual(s["expected_genres"], (VideoGenre.CHALLENGE,))
            vpath = _video_path(manifest_path, s["video"])
            if not vpath.exists():
                self.skipTest(
                    "optional benchmark media is not checked out; "
                    f"cannot validate challenge samples ({vpath})"
                )


if __name__ == "__main__":
    unittest.main()
