"""Unit tests for the Unified Multi-Genre Subtitle Design System."""

from __future__ import annotations

from pathlib import Path
import unittest

from src.core.contracts import (
    BOTTOM_CENTER_SAFE,
    LOWER_LEFT,
    LOWER_RIGHT,
    ContentCategory,
)
from src.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    LayoutConfig,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from src._3_creative.placement.placement_policy import (
    AestheticScorer,
    CaptionContext,
    PlacementArchetype,
    PlacementPolicyConfig,
    PlacementPolicyEngine,
    SceneEvidence,
    resolve_placement_archetype,
)
from src._3_creative.style.genre_registry import (
    GENRE_DESIGN_SYSTEMS,
    detect_video_genre,
    get_genre_design,
    resolve_genre_design,
)
from src._3_creative.typography.typography import (
    FONT_PAIRS,
    FONT_REGISTRY,
    resolve_font_pair,
)


class GenreDesignSystemTests(unittest.TestCase):
    """Test suite verifying genre-matched typography, placement policies, and design resolutions."""

    def test_all_five_genre_font_pairs_exist_and_resolve(self):
        """Verify all 5 curated font pairs exist and point to valid bundled font files."""
        expected_pairs = (
            "podcast_editorial",
            "tech_geometric",
            "educational_focus",
            "social_impact",
            "cinematic_story",
        )
        for pair_key in expected_pairs:
            self.assertIn(pair_key, FONT_PAIRS, f"Missing pair: {pair_key}")
            resolved = resolve_font_pair(pair_key)
            self.assertTrue(
                resolved.primary_font.path.is_file(),
                f"Primary font file does not exist: {resolved.primary_font.path}",
            )
            self.assertTrue(
                resolved.highlight_font.path.is_file(),
                f"Highlight font file does not exist: {resolved.highlight_font.path}",
            )
            self.assertGreater(resolved.primary_scale, 0.5)
            self.assertGreater(resolved.highlight_scale, 0.5)

    def test_genre_design_registry_completeness(self):
        """Verify all major ContentCategories map to distinct, fully configured design systems."""
        core_categories = (
            ContentCategory.PODCAST_INTERVIEW,
            ContentCategory.PRODUCT_TECH,
            ContentCategory.EDUCATIONAL_TUTORIAL,
            ContentCategory.SOCIAL_ENTERTAINMENT,
            ContentCategory.SPORTS,
            ContentCategory.CINEMATIC_STORY,
            ContentCategory.TALKING_HEAD,
        )
        for cat in core_categories:
            design = get_genre_design(cat)
            self.assertEqual(design.category, cat)
            self.assertTrue(len(design.name) > 0)
            self.assertTrue(design.font_pair_key in FONT_PAIRS)
            self.assertTrue(design.primary_color.startswith("#"))
            self.assertTrue(design.highlight_color.startswith("#"))
            self.assertGreater(design.font_size_landscape, 30)
            self.assertGreater(design.font_size_portrait, 30)

    def test_resolve_genre_design_landscape_and_portrait(self):
        """Verify resolve_genre_design produces correct StyleConfig and LayoutConfig."""
        # Product Tech - Landscape
        style_land, layout_land, design_land = resolve_genre_design(
            ContentCategory.PRODUCT_TECH, is_portrait=False
        )
        self.assertEqual(style_land.font_size, design_land.font_size_landscape)
        self.assertEqual(layout_land.margin_x, 80)
        self.assertTrue(style_land.uppercase)
        self.assertTrue(style_land.style_v3)
        self.assertEqual(style_land.highlight_color, "#00E5FF")

        # Product Tech - Portrait
        style_port, layout_port, design_port = resolve_genre_design(
            ContentCategory.PRODUCT_TECH, is_portrait=True
        )
        self.assertEqual(style_port.font_size, design_port.font_size_portrait)
        self.assertEqual(layout_port.margin_x, 48)
        self.assertEqual(layout_port.margin_y, 175)

    def test_genre_heuristic_classification(self):
        """Verify detect_video_genre correctly maps video names and text cues."""
        self.assertEqual(
            detect_video_genre("assets/inputs/asus_product_tech.mp4"),
            ContentCategory.PRODUCT_TECH,
        )
        self.assertEqual(
            detect_video_genre("assets/inputs/how_to_speak_better_clip.mp4"),
            ContentCategory.EDUCATIONAL_TUTORIAL,
        )
        self.assertEqual(
            detect_video_genre("assets/inputs/you_are_not_lazy_motivation_clip.mp4"),
            ContentCategory.SOCIAL_ENTERTAINMENT,
        )
        self.assertEqual(
            detect_video_genre("assets/inputs/dying_father_promise_story_clip.mp4"),
            ContentCategory.CINEMATIC_STORY,
        )
        self.assertEqual(
            detect_video_genre("assets/inputs/tom_holland_social_anxiety_01.mp4"),
            ContentCategory.PODCAST_INTERVIEW,
        )
        self.assertEqual(
            detect_video_genre("assets/inputs/smriti_mandhana_emotions_interview_clip.mp4"),
            ContentCategory.PODCAST_INTERVIEW,
        )

    def test_product_tech_subject_opposing_policy(self):
        """Verify SUBJECT_OPPOSING places captions on opposite side of detected product."""
        config = PlacementPolicyConfig()
        scorer = AestheticScorer(config)

        def make_evidence(product_cx: float) -> SceneEvidence:
            return SceneEvidence(
                start_time=0.0,
                end_time=2.0,
                scene_cut=False,
                sampled_frame_count=1,
                max_person_map=None,
                mean_person_map=None,
                max_head_map=None,
                mean_clutter_map=None,
                mean_motion_map=None,
                dominant_subject_cx=product_cx,
                dominant_subject_cy=0.5,
                dominant_subject_area=0.2,
                detection_confidence=0.9,
                is_portrait=False,
                dominant_product_cx=product_cx,
            )

        # 1. Product detected on right (cx = 0.70) -> Should strongly favor LOWER_LEFT
        evidence_right = make_evidence(0.70)
        cap_context = CaptionContext(
            caption_id=0,
            text="Dual screen OLED display",
            start=0.0,
            end=2.0,
            words=[],
            estimated_width_ratio=0.30,
            estimated_height_ratio=0.08,
            shot_id=0,
        )
        score_left = scorer.score(LOWER_LEFT, evidence_right, PlacementArchetype.SUBJECT_OPPOSING, cap_context)
        score_right = scorer.score(LOWER_RIGHT, evidence_right, PlacementArchetype.SUBJECT_OPPOSING, cap_context)
        self.assertGreater(score_left, score_right, "When product is on right, LOWER_LEFT must score higher than LOWER_RIGHT")

        # 2. Product detected on left (cx = 0.30) -> Should strongly favor LOWER_RIGHT
        evidence_left = make_evidence(0.30)
        score_left_2 = scorer.score(LOWER_LEFT, evidence_left, PlacementArchetype.SUBJECT_OPPOSING, cap_context)
        score_right_2 = scorer.score(LOWER_RIGHT, evidence_left, PlacementArchetype.SUBJECT_OPPOSING, cap_context)
        self.assertGreater(score_right_2, score_left_2, "When product is on left, LOWER_RIGHT must score higher than LOWER_LEFT")

    def test_cinematic_story_design_invariants(self):
        """Verify Cinematic Story design enforces literary elegance, ivory/gold colors, and non-uppercase."""
        style, layout, design = resolve_genre_design(ContentCategory.CINEMATIC_STORY)
        self.assertFalse(style.uppercase, "Cinematic story must not force uppercase")
        self.assertEqual(style.font_color, "#F7E7CE", "Cinematic story uses soft ivory primary text")
        self.assertEqual(style.highlight_color, "#E2B057", "Cinematic story uses antique gold highlight")
        self.assertEqual(design.font_pair_key, "cinematic_story")
        self.assertEqual(design.editorial_word_limit, 2)

    def test_social_impact_design_invariants(self):
        """Verify Social Impact design enforces punchy uppercase, coral pop, and high energy."""
        style, layout, design = resolve_genre_design(ContentCategory.SOCIAL_ENTERTAINMENT)
        self.assertTrue(style.uppercase, "Social impact enforces bold uppercase display")
        self.assertEqual(style.highlight_color, "#FF6B4A", "Social impact uses energetic coral highlight")
        self.assertEqual(design.font_pair_key, "social_impact")
        self.assertEqual(style.word_reveal_duration_ms, 80, "Social impact uses snappy fast word reveal")


if __name__ == "__main__":
    unittest.main()
