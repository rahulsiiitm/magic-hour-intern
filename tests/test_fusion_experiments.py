import json
import unittest

from magic_hour_subtitles.content_classification import GenreCandidate, GenreFusion, GenrePrediction, VideoGenre
from magic_hour_subtitles.style_profiles import ContentCategory
from scripts.classification_fusion_experiments import (
    Aggregation, FusionStrategy, aggregate_category_scores, determine_winners,
    evaluate_strategies, run_strategy,
)
from scripts.evaluate_fusion_strategies import (
    build_report, collect_fusion_evaluation, serialize_csv, serialize_markdown,
    serialize_report, summarize,
)


def modality(genre, category, score, candidates=None, evidence=()):
    return {
        "genre": genre, "category": category, "score": score,
        "candidates": candidates or [], "evidence": evidence,
    }


def evaluation_row(sample_id, expected_genres, expected_category, transcript, visual, *, split="dev"):
    return {
        "id": sample_id, "video": f"inputs/{sample_id}.mp4", "split": split,
        "label_confidence": "clear", "notes": "synthetic",
        "expected_genres": expected_genres, "expected_category": expected_category,
        "transcript": transcript, "visual": visual,
        "transcript_error": None, "visual_error": None,
    }


class FusionExperimentTests(unittest.TestCase):
    def test_category_max_top_k_and_normalized_support(self):
        candidates = (
            GenreCandidate(VideoGenre.PRODUCT_REVIEW, .64),
            GenreCandidate(VideoGenre.TECH_DEMO, .62),
            GenreCandidate(VideoGenre.GAMEPLAY, .65),
        )
        maximum = aggregate_category_scores(candidates, Aggregation.MAX)
        pooled = aggregate_category_scores(candidates, Aggregation.TOP_K_MEAN)
        support = aggregate_category_scores(candidates, Aggregation.NORMALIZED_SUM)
        self.assertEqual(maximum[ContentCategory.PRODUCT_TECH], .64)
        self.assertAlmostEqual(pooled[ContentCategory.PRODUCT_TECH], .63)
        self.assertGreater(support[ContentCategory.PRODUCT_TECH], maximum[ContentCategory.PRODUCT_TECH])

    def test_unknown_is_not_category_evidence(self):
        scores = aggregate_category_scores(
            (GenreCandidate(VideoGenre.UNKNOWN, .9),), Aggregation.MAX,
        )
        self.assertEqual(scores, {})
        unknown = GenrePrediction(VideoGenre.UNKNOWN, 0)
        for strategy in FusionStrategy:
            self.assertIs(run_strategy(strategy, unknown, unknown).genre, VideoGenre.UNKNOWN)

    def test_same_category_support_rescue_and_soft_disagreement(self):
        unknown = GenrePrediction(VideoGenre.UNKNOWN, 0)
        visual = GenrePrediction(VideoGenre.UNKNOWN, 0, candidates=(
            GenreCandidate(VideoGenre.MEME, .623),
            GenreCandidate(VideoGenre.GAMING_STREAM, .622),
            GenreCandidate(VideoGenre.GAMEPLAY, .618),
        ))
        rescued = run_strategy(FusionStrategy.SUPPORT_RESCUE, unknown, visual)
        self.assertIs(rescued.category, ContentCategory.GAMING_STREAM)

        transcript = GenrePrediction(VideoGenre.PERSONAL_STORY, .624)
        podcast = GenrePrediction(VideoGenre.PODCAST, .632)
        softened = run_strategy(FusionStrategy.SOFT_DISAGREEMENT, transcript, podcast)
        self.assertIs(softened.category, ContentCategory.PODCAST_INTERVIEW)
        self.assertAlmostEqual(softened.confidence, .602)

        same_category = GenrePrediction(VideoGenre.TECH_DEMO, .7)
        supporting = GenrePrediction(VideoGenre.PRODUCT_REVIEW, .7)
        self.assertEqual(
            run_strategy(FusionStrategy.SOFT_DISAGREEMENT, same_category, supporting),
            GenreFusion().fuse(same_category, supporting),
        )

    def test_experiments_are_deterministic_and_match_promoted_soft_disagreement(self):
        transcript = GenrePrediction(VideoGenre.TECH_DEMO, .8)
        visual = GenrePrediction(VideoGenre.GAMEPLAY, .8)
        before = GenreFusion().fuse(transcript, visual)
        first = [run_strategy(strategy, transcript, visual) for strategy in FusionStrategy]
        second = [run_strategy(strategy, transcript, visual) for strategy in FusionStrategy]
        after = GenreFusion().fuse(transcript, visual)
        self.assertEqual(first, second)
        self.assertEqual(before, after)
        self.assertEqual(
            run_strategy(FusionStrategy.SOFT_DISAGREEMENT, transcript, visual),
            after,
        )
        self.assertIs(after.genre, VideoGenre.TECH_DEMO)
        self.assertAlmostEqual(after.confidence, .77)

    def test_annotations_cover_improvement_and_low_confidence_error(self):
        rows = evaluate_strategies([evaluation_row(
            "improved", ["podcast"], "podcast-interview",
            modality("unknown", "other", 0, candidates=[
                {"genre": "podcast", "category": "podcast-interview", "score": .65},
            ]),
            modality("unknown", "other", 0, candidates=[
                {"genre": "gameplay", "category": "gaming-stream", "score": .61},
            ]),
        )])
        row = rows[0]
        self.assertEqual(row["disagreement"]["type"], "both-unknown")
        self.assertFalse(row["disagreement"]["genre_disagreement"])
        self.assertFalse(row["disagreement"]["category_disagreement"])
        self.assertIsNone(row["disagreement"]["confidence_gap"])
        self.assertEqual(row["disagreement"]["correct_modality"], "neither")
        self.assertTrue(row["strategies"]["current"]["low_confidence_error"])
        self.assertEqual(row["strategies"]["current"]["change_outcome"], "baseline")
        self.assertEqual(row["strategies"]["category-top-k"]["change_outcome"], "improved")
        self.assertTrue(row["winner_determinable"])
        self.assertIn("category-top-k", row["winning_strategies"])
        self.assertEqual(summarize(rows)["category-top-k"]["improved_count"], 1)

    def test_annotations_cover_regression_high_confidence_and_unchanged(self):
        rows = evaluate_strategies([evaluation_row(
            "regression", ["podcast"], "podcast-interview",
            modality("podcast", "podcast-interview", .70),
            modality("unknown", "other", .59, candidates=[
                {"genre": "gameplay", "category": "gaming-stream", "score": .90},
            ]),
        )])
        row = rows[0]
        self.assertEqual(row["disagreement"]["type"], "one-unknown")
        self.assertIsNone(row["disagreement"]["confidence_gap"])
        self.assertEqual(row["strategies"]["category-max"]["change_outcome"], "worsened")
        self.assertTrue(row["strategies"]["category-max"]["high_confidence_error"])
        self.assertEqual(row["strategies"]["soft-disagreement"]["change_outcome"], "unchanged")
        self.assertFalse(row["strategies"]["soft-disagreement"]["changed_from_production_category"])

    def test_changed_neutral_and_same_category_disagreement(self):
        changed = evaluate_strategies([evaluation_row(
            "neutral", ["sports-highlight"], "sports",
            modality("tech-demo", "product-tech", .80, candidates=[
                {"genre": "tech-demo", "category": "product-tech", "score": .60},
            ]),
            modality("podcast", "podcast-interview", .70, candidates=[
                {"genre": "podcast", "category": "podcast-interview", "score": .90},
            ]),
        )])[0]
        self.assertEqual(changed["strategies"]["category-max"]["change_outcome"], "changed-neutral")

        same = evaluate_strategies([evaluation_row(
            "same", ["tech-demo", "product-review"], "product-tech",
            modality("tech-demo", "product-tech", .75),
            modality("product-review", "product-tech", .70),
        )])[0]
        self.assertEqual(same["disagreement"]["type"], "same-category")
        self.assertTrue(same["disagreement"]["genre_disagreement"])
        self.assertFalse(same["disagreement"]["category_disagreement"])

    def test_none_and_unknown_disagreement_annotations(self):
        raw = [
            evaluation_row("none", ["podcast"], "podcast-interview",
                           modality("podcast", "podcast-interview", .7),
                           modality("podcast", "podcast-interview", .7)),
            evaluation_row("both", ["unknown"], "other",
                           modality("unknown", "other", 0),
                           modality("unknown", "other", 0)),
        ]
        rows = evaluate_strategies(raw)
        self.assertEqual(rows[0]["disagreement"]["type"], "none")
        self.assertEqual(rows[1]["disagreement"]["type"], "both-unknown")
        self.assertFalse(rows[1]["disagreement"]["genre_disagreement"])
        self.assertEqual(rows[1]["disagreement"]["correct_modality"], "both")

    def test_winner_determination_and_ties_do_not_use_confidence(self):
        one, determinable = determine_winners({
            "current": {"category_match": False},
            "only": {"category_match": True},
            "other": {"category_match": False},
        })
        self.assertTrue(determinable)
        self.assertEqual(one, ["only"])
        tied, determinable = determine_winners({
            "first": {"category_match": True},
            "second": {"category_match": True},
            "wrong": {"category_match": False},
        })
        self.assertTrue(determinable)
        self.assertEqual(tied, ["first", "second"])
        self.assertEqual(determine_winners({"a": {"category_match": True}}), ([], False))
        self.assertEqual(determine_winners({"a": {"category_match": False}}), ([], False))

    def test_dev_holdout_aggregation_and_empty_input(self):
        raw = [
            evaluation_row("dev", ["podcast"], "podcast-interview",
                           modality("podcast", "podcast-interview", .7),
                           modality("podcast", "podcast-interview", .7)),
            evaluation_row("holdout", ["sports-highlight"], "sports",
                           modality("unknown", "other", 0),
                           modality("unknown", "other", 0), split="holdout"),
        ]
        rows = evaluate_strategies(raw)
        report = build_report(rows, (), "manifest.json", (), evaluated_at="2026-01-01T00:00:00+00:00")
        self.assertEqual(report["summary"]["dev"]["current"]["category_hits"], 1)
        self.assertEqual(report["summary"]["holdout"]["current"]["category_hits"], 0)
        empty = summarize([])["current"]
        self.assertEqual(empty["evaluated_count"], 0)
        self.assertIsNone(empty["category_accuracy"])
        self.assertEqual(empty["cross_category_disagreement_accuracy"]["total"], 0)

    def test_serialization_is_deterministic_and_schema_is_machine_readable(self):
        rows = evaluate_strategies([evaluation_row(
            "stable", ["podcast"], "podcast-interview",
            modality("podcast", "podcast-interview", .7),
            modality("podcast", "podcast-interview", .7),
        )])
        report = build_report(rows, (), "manifest.json", (), evaluated_at="2026-01-01T00:00:00+00:00")
        first = serialize_report(report)
        self.assertEqual(first, serialize_report(report))
        self.assertEqual(json.loads(first)["schema_version"], 1)
        csv_output = serialize_csv(rows)
        self.assertEqual(csv_output, serialize_csv(rows))
        self.assertIn("current_change_outcome", csv_output.splitlines()[0])
        markdown = serialize_markdown(report)
        self.assertEqual(markdown, serialize_markdown(report))
        self.assertIn("## Historical holdout comparison", markdown)
        self.assertIn("## Final holdout comparison", markdown)
        self.assertIn("absent from the full benchmark", markdown)
        self.assertIn("`podcast-interview`", markdown)

    def test_fusion_evaluation_excludes_sealed_rows_without_explicit_flag(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.json"
            path.write_text(json.dumps({"samples": [
                {"id": "dev", "video": "dev.mp4", "expected_category": "other",
                 "expected_genres": ["unknown"], "split": "dev", "label_confidence": "clear"},
                {"id": "viewed", "video": "viewed.mp4", "expected_category": "other",
                 "expected_genres": ["unknown"], "split": "holdout", "label_confidence": "clear"},
                {"id": "sealed", "video": "sealed.mp4", "expected_category": "other",
                 "expected_genres": ["unknown"], "split": "final-holdout", "label_confidence": "clear"},
            ]}), encoding="utf-8")
            _, requested, rows, skipped = collect_fusion_evaluation(path)
            self.assertEqual([sample["id"] for sample in requested], ["dev", "viewed"])
            self.assertEqual(rows, [])
            self.assertEqual([sample["id"] for sample in skipped], ["dev", "viewed"])

            _, requested, rows, skipped = collect_fusion_evaluation(
                path, include_final_holdout=True,
            )
            self.assertEqual([sample["id"] for sample in requested], ["dev", "viewed", "sealed"])
            self.assertEqual(rows, [])
            self.assertEqual([sample["id"] for sample in skipped], ["dev", "viewed", "sealed"])

    def test_production_package_does_not_import_experimental_evaluation(self):
        from pathlib import Path

        production = Path(__file__).resolve().parents[1] / "magic_hour_subtitles"
        imports = [
            path for path in production.rglob("*.py")
            if "classification_fusion_experiments" in path.read_text(encoding="utf-8")
        ]
        self.assertEqual(imports, [])


if __name__ == "__main__":
    unittest.main()
