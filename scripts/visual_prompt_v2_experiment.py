"""Evaluation-only Visual Prompt V2 experiment.

Compares production visual genre prompts (control) against Visual Prompt V2
over the exact same decoded frames and CLIP model.
Production code and production VISUAL_DESCRIPTIONS are untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Mapping, Sequence

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import CLIPModel, CLIPProcessor

from magic_hour_subtitles.content_classification import (
    GenreCandidate, GenrePrediction, RepresentativeFrame, VideoGenre,
    genre_to_content_category, GenreFusion,
)
from magic_hour_subtitles.style_profiles import ContentCategory
from magic_hour_subtitles.visual_genre import (
    VISUAL_DESCRIPTIONS as VISUAL_DESCRIPTIONS_V1,
    OpenCVFrameDecoder, SemanticVisualGenreClassifier,
)
from magic_hour_subtitles.ffmpeg import get_video_info
from scripts.evaluate_visual_classification import (
    load_manifest, select_evaluation_samples, _video_path,
    build_transcript_classifier, transcribe_video,
)

VISUAL_DESCRIPTIONS_V2: dict[VideoGenre, str] = {
    VideoGenre.PODCAST: "hosts talking in a podcast studio equipped with table microphones and headphones",
    VideoGenre.INTERVIEW: "an interviewer and guest in a two-person conversational setup or alternating interview dialogue",
    VideoGenre.COMMENTARY: "a video presenter speaking to camera delivering political, cultural, or news commentary",
    VideoGenre.PERSONAL_STORY: "a person speaking directly to camera in an intimate testimonial or personal reflection",
    VideoGenre.TALKING_HEAD_EXPLAINER: "a presenter directly addressing the camera while explaining with visual concepts, slides, or demonstration props",
    VideoGenre.TUTORIAL: "an instructional step-by-step demonstration of a physical skill, craft, or technique",
    VideoGenre.EDUCATIONAL_EXPLAINER: "an educational science demonstration, instructional experiment, or explanatory diagram",
    VideoGenre.LECTURE: "an instructor or lecturer teaching in a classroom or auditorium with a presentation board or projected slides",
    VideoGenre.HOW_TO: "a screen recording or interface walkthrough demonstrating how to use software",
    VideoGenre.PRODUCT_REVIEW: "a reviewer holding, examining, and testing a consumer product or gadget in close-up",
    VideoGenre.UNBOXING: "hands opening retail product packaging and removing accessories from a box",
    VideoGenre.TECH_DEMO: "devices, computer hardware, or electronic technology being actively demonstrated",
    VideoGenre.PRODUCT_SHOWCASE: "commercial studio close-ups highlighting the sleek industrial design and materials of a product",
    VideoGenre.COMPARISON: "two physical consumer products displayed side by side for a direct product comparison",
    VideoGenre.COMEDY: "actors or comedians performing a humorous sketch, comedy scene, or physical slapstick",
    VideoGenre.MEME: "a humorous viral internet meme template or absurdist social media meme format",
    VideoGenre.CHALLENGE: "people participating in an entertaining physical stunt, contest, or competitive viral challenge",
    VideoGenre.SOCIAL_SKIT: "creators performing a short scripted comedy skit or narrative social drama",
    VideoGenre.GAMEPLAY: "active video game gameplay footage inside a virtual game world with health bars or game crosshair",
    VideoGenre.GAMING_STREAM: "live video game stream with a streamer facecam in a corner window and live chat overlay",
    VideoGenre.SPORTS_HIGHLIGHT: "athletes competing in an active sports match or athletic game with scoreboards",
    VideoGenre.SPORTS_COMMENTARY: "sports commentators or analysts discussing match footage and game tactics",
    VideoGenre.FITNESS_ACTION: "an athlete or trainer demonstrating workout exercises, gym movements, or fitness routines",
    VideoGenre.CINEMATIC_MONTAGE: "atmospheric cinematic scenery, artistic B-roll, and panoramic landscape compositions",
    VideoGenre.SHORT_FILM: "a dramatic narrative scene from a scripted short movie or cinematic story with cinematic lighting",
    VideoGenre.TRAVEL_STORY: "travel video footage of travelers exploring foreign cities, cultural landmarks, and scenic destinations",
    VideoGenre.DOCUMENTARY: "non-fiction documentary scenes exploring real-world history, events, or social subjects",
}


class DualPromptCLIPEvaluator:
    """Evaluates V1 and V2 visual descriptions on the exact same frame images."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
        self.model = CLIPModel.from_pretrained(model_name, local_files_only=True).cpu().eval()
        
        # Precompute normalized text embeddings for V1 and V2
        self.v1_genres = tuple(VISUAL_DESCRIPTIONS_V1.keys())
        self.v2_genres = tuple(VISUAL_DESCRIPTIONS_V2.keys())
        
        with torch.inference_mode():
            v1_inputs = self.processor(
                text=[f"A video frame showing {text}." for text in VISUAL_DESCRIPTIONS_V1.values()],
                return_tensors="pt", padding=True,
            )
            v1_embeds = self.model.get_text_features(**v1_inputs)
            self.v1_text_embeds = v1_embeds / v1_embeds.norm(p=2, dim=-1, keepdim=True)

            v2_inputs = self.processor(
                text=[f"A video frame showing {text}." for text in VISUAL_DESCRIPTIONS_V2.values()],
                return_tensors="pt", padding=True,
            )
            v2_embeds = self.model.get_text_features(**v2_inputs)
            self.v2_text_embeds = v2_embeds / v2_embeds.norm(p=2, dim=-1, keepdim=True)

    def classify_both(
        self, frames: Sequence[RepresentativeFrame]
    ) -> tuple[tuple[GenreCandidate, ...], tuple[GenreCandidate, ...]]:
        if not frames:
            return (), ()
        with torch.inference_mode():
            img_inputs = self.processor(images=[f.image for f in frames], return_tensors="pt")
            img_embeds = self.model.get_image_features(**img_inputs)
            img_embeds = img_embeds / img_embeds.norm(p=2, dim=-1, keepdim=True)

            # V1
            v1_sims = (img_embeds @ self.v1_text_embeds.T).mean(dim=0).tolist()
            v1_cands = tuple(
                GenreCandidate(genre, max(0.0, min(1.0, (score + 1.0) / 2.0)))
                for genre, score in zip(self.v1_genres, v1_sims)
            )

            # V2
            v2_sims = (img_embeds @ self.v2_text_embeds.T).mean(dim=0).tolist()
            v2_cands = tuple(
                GenreCandidate(genre, max(0.0, min(1.0, (score + 1.0) / 2.0)))
                for genre, score in zip(self.v2_genres, v2_sims)
            )

        return v1_cands, v2_cands


def gate_candidates(
    candidates: Sequence[GenreCandidate],
    frame_count: int,
    *,
    min_score: float = 0.60,
    min_margin: float = 0.005,
) -> GenrePrediction:
    if not candidates:
        return GenrePrediction(VideoGenre.UNKNOWN, 0.0, ("visual:no frames",))
    ranked = tuple(sorted(candidates, key=lambda c: (-c.score, c.genre.value)))
    top = ranked[0]
    margin = top.score - ranked[1].score if len(ranked) > 1 else top.score
    evidence = ("visual:LocalCLIPGenreModel", f"visual:frames={frame_count}", f"visual:margin={margin:.3f}")
    if top.score < min_score or margin < min_margin:
        return GenrePrediction(VideoGenre.UNKNOWN, min(top.score, 0.59), (*evidence, "visual:weak or ambiguous"), ranked[:3])
    return GenrePrediction(top.genre, top.score, evidence, ranked[:3])


def evaluate_v2_experiment(manifest_path="benchmarks/visual_classification_manifest.json"):
    manifest_samples = load_manifest(manifest_path)
    # Analysis set only: 22 dev, 5 historical holdout, 0 final-holdout
    samples = select_evaluation_samples(manifest_samples, split="all", include_final_holdout=False)
    
    print(f"Loaded {len(samples)} analysis samples (final-holdout excluded).")
    
    evaluator = DualPromptCLIPEvaluator()
    decoder = OpenCVFrameDecoder()
    fusion = GenreFusion()
    transcript_classifier = build_transcript_classifier("hybrid")
    
    # Initialize whisper if needed for end-to-end fusion comparison
    from faster_whisper import WhisperModel
    whisper = WhisperModel("small.en", device="cpu", compute_type="int8", local_files_only=True)

    results = []

    for idx, sample in enumerate(samples, 1):
        vpath = _video_path(Path(manifest_path), sample["video"])
        vinfo = get_video_info(vpath)
        print(f"[{idx}/{len(samples)}] Decoding & classifying {sample['id']}...")

        # Transcribe for optional end-to-end fusion check
        if "transcript" in sample:
            text = sample["transcript"]
        else:
            text, _ = transcribe_video(whisper, vpath)
        t_pred = transcript_classifier.classify(text)

        # Decode frames
        frames = decoder.decode(vpath, vinfo.duration)
        v1_cands, v2_cands = evaluator.classify_both(frames)

        # Apply standard production gating logic (min_score=0.60, min_margin=0.005)
        v1_pred = gate_candidates(v1_cands, len(frames))
        v2_pred = gate_candidates(v2_cands, len(frames))

        # End-to-end production fusion
        v1_fused = fusion.fuse(t_pred, v1_pred)
        v2_fused = fusion.fuse(t_pred, v2_pred)

        exp_cat = sample["expected_category_value"].value
        exp_genres = [g.value for g in sample["expected_genres"]]

        results.append({
            "id": sample["id"],
            "split": sample["split"],
            "expected_category": exp_cat,
            "expected_genres": exp_genres,
            "frame_count": len(frames),
            "transcript_pred": {
                "category": genre_to_content_category(t_pred.genre).value,
                "genre": t_pred.genre.value,
                "confidence": t_pred.confidence,
            },
            "v1": {
                "prediction": {
                    "category": genre_to_content_category(v1_pred.genre).value,
                    "genre": v1_pred.genre.value,
                    "confidence": v1_pred.confidence,
                    "evidence": list(v1_pred.evidence),
                },
                "candidates": [
                    {"category": genre_to_content_category(c.genre).value, "genre": c.genre.value, "score": round(c.score, 4)}
                    for c in sorted(v1_cands, key=lambda c: -c.score)
                ],
                "fused": {
                    "category": v1_fused.category.value,
                    "genre": v1_fused.genre.value,
                    "confidence": v1_fused.confidence,
                }
            },
            "v2": {
                "prediction": {
                    "category": genre_to_content_category(v2_pred.genre).value,
                    "genre": v2_pred.genre.value,
                    "confidence": v2_pred.confidence,
                    "evidence": list(v2_pred.evidence),
                },
                "candidates": [
                    {"category": genre_to_content_category(c.genre).value, "genre": c.genre.value, "score": round(c.score, 4)}
                    for c in sorted(v2_cands, key=lambda c: -c.score)
                ],
                "fused": {
                    "category": v2_fused.category.value,
                    "genre": v2_fused.genre.value,
                    "confidence": v2_fused.confidence,
                }
            }
        })

    return results


def summarize_visual_metrics(results, version_key="v1"):
    total = len(results)
    cat_hits = 0
    genre_hits = 0
    unknown_count = 0
    high_conf_errors = 0
    margin_rejected_correct_top1 = 0
    top1_cat_hits = 0
    top3_cat_hits = 0
    ranks_correct_cat = []

    per_category = {}

    for row in results:
        exp_cat = row["expected_category"]
        exp_genres = row["expected_genres"]
        v = row[version_key]
        pred_cat = v["prediction"]["category"]
        pred_genre = v["prediction"]["genre"]
        conf = v["prediction"]["confidence"]
        cands = v["candidates"]

        per_category.setdefault(exp_cat, {"total": 0, "cat_hits": 0, "genre_hits": 0})
        per_category[exp_cat]["total"] += 1

        is_cat_hit = pred_cat == exp_cat
        is_genre_hit = pred_genre in exp_genres

        if is_cat_hit:
            cat_hits += 1
            per_category[exp_cat]["cat_hits"] += 1
        if is_genre_hit:
            genre_hits += 1
            per_category[exp_cat]["genre_hits"] += 1

        if pred_genre == "unknown":
            unknown_count += 1
        elif not is_cat_hit and conf >= 0.60:
            high_conf_errors += 1

        # Check raw candidates
        top1 = cands[0]
        if top1["category"] == exp_cat:
            top1_cat_hits += 1
            if pred_genre == "unknown":
                margin_rejected_correct_top1 += 1

        # Top 3 check
        top3_cats = [c["category"] for c in cands[:3]]
        if exp_cat in top3_cats:
            top3_cat_hits += 1

        # Rank of correct category
        cat_rank = next((idx for idx, c in enumerate(cands) if c["category"] == exp_cat), None)
        if cat_rank is not None:
            ranks_correct_cat.append(cat_rank)

    mean_rank = (sum(ranks_correct_cat) / len(ranks_correct_cat)) if ranks_correct_cat else None

    return {
        "total": total,
        "category_hits": cat_hits,
        "category_accuracy": cat_hits / total if total else 0.0,
        "genre_hits": genre_hits,
        "genre_accuracy": genre_hits / total if total else 0.0,
        "unknown_count": unknown_count,
        "unknown_rate": unknown_count / total if total else 0.0,
        "high_confidence_errors": high_conf_errors,
        "margin_rejected_correct_top1": margin_rejected_correct_top1,
        "top1_category_recall": top1_cat_hits / total if total else 0.0,
        "top1_category_count": top1_cat_hits,
        "top3_category_recall": top3_cat_hits / total if total else 0.0,
        "top3_category_count": top3_cat_hits,
        "mean_rank_correct_category": mean_rank,
        "per_category": per_category,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="benchmarks/visual_classification_manifest.json")
    parser.add_argument("--output", default="outputs/visual_prompt_v2_comparison.json")
    args = parser.parse_args()

    results = evaluate_v2_experiment(args.manifest)
    
    v1_summary = summarize_visual_metrics(results, "v1")
    v2_summary = summarize_visual_metrics(results, "v2")

    comparison = {
        "v1_production_control": v1_summary,
        "v2_experiment": v2_summary,
        "rows": results,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print(f"\nExperiment complete. Saved comparison to {out_path}")


if __name__ == "__main__":
    main()
