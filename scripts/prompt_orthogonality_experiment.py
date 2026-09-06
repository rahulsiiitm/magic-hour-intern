"""Evaluation-only Prompt Orthogonality Experiment: Sports-Highlight vs Challenge.

Evaluates candidate prompt variants designed to eliminate cross-category semantic
overlap between sports-highlight and challenge.
All gating uses the category-aware margin gate (min_score=0.60, min_margin=0.005).

Production code, prompts, thresholds, taxonomy, and fusion remain untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import CLIPModel, CLIPProcessor

from magic_hour_subtitles.content_classification import (
    GenreCandidate, GenrePrediction, VideoGenre, genre_to_content_category,
    GenreFusion, ContentCategory,
)
from scripts.visual_prompt_v2_experiment import VISUAL_DESCRIPTIONS_V2
from scripts.category_aware_margin_experiment import (
    gate_category_aware_margin, gate_genre_margin,
)

CHALLENGE_VARIANTS: dict[str, str] = {
    "C0_v2_baseline": "people participating in an entertaining physical stunt, contest, or competitive viral challenge",
    "C1_staged_dare": "creators or participants performing an intentionally staged viral challenge, internet dare, unusual stunt, or party game",
    "C2_social_viral": "people participating in an internet viral challenge, social media dare, obstacle stunt, or novelty game",
    "C3_outside_sports": "creators performing an intentionally staged challenge, viral dare, or novelty stunt outside of an organized sports match",
    "C4_social_novelty": "people in a social media video performing an internet challenge, funny dare, or staged novelty stunt",
}

SPORTS_VARIANTS: dict[str, str] = {
    "S0_v2_baseline": "athletes competing in an active sports match or athletic game with scoreboards",
    "S1_organized_match": "athletes in uniforms competing in an organized sports match, tournament game, or athletic highlight replay on a court, field, or stadium",
    "S2_court_field": "athletes playing in a competitive sports match, athletic game, or tournament highlight clip on a court, field, or pitch",
}

CANDIDATE_CONFIGS: dict[str, dict[str, str]] = {
    "V2_baseline":      {"sports": "S0_v2_baseline",    "challenge": "C0_v2_baseline"},
    "V2.1_Cand1_C1":    {"sports": "S0_v2_baseline",    "challenge": "C1_staged_dare"},
    "V2.1_Cand2_C2":    {"sports": "S0_v2_baseline",    "challenge": "C2_social_viral"},
    "V2.1_Cand3_C3":    {"sports": "S0_v2_baseline",    "challenge": "C3_outside_sports"},
    "V2.1_Cand4_C4":    {"sports": "S0_v2_baseline",    "challenge": "C4_social_novelty"},
    "V2.1_Cand5_S1_C1": {"sports": "S1_organized_match", "challenge": "C1_staged_dare"},
    "V2.1_Cand6_S1_C2": {"sports": "S1_organized_match", "challenge": "C2_social_viral"},
    "V2.1_Cand7_S2_C1": {"sports": "S2_court_field",     "challenge": "C1_staged_dare"},
}


def build_candidate_prompt_dict(sports_key: str, challenge_key: str) -> dict[VideoGenre, str]:
    prompts = dict(VISUAL_DESCRIPTIONS_V2)
    prompts[VideoGenre.SPORTS_HIGHLIGHT] = SPORTS_VARIANTS[sports_key]
    prompts[VideoGenre.CHALLENGE] = CHALLENGE_VARIANTS[challenge_key]
    return prompts


def build_text_embeddings(model, processor, sports_text: str, challenge_text: str):
    prompts = dict(VISUAL_DESCRIPTIONS_V2)
    prompts[VideoGenre.SPORTS_HIGHLIGHT] = sports_text
    prompts[VideoGenre.CHALLENGE] = challenge_text
    
    genres = tuple(prompts.keys())
    texts = [f"A video frame showing {prompts[g]}." for g in genres]
    
    with torch.inference_mode():
        inputs = processor(text=texts, return_tensors="pt", padding=True)
        embeds = model.get_text_features(**inputs)
        embeds = embeds / embeds.norm(p=2, dim=-1, keepdim=True)
    return genres, embeds


def run_experiment(
    cache_path: str = "outputs/cached_frame_embeddings.pt",
    transcripts_path: str = "outputs/visual_prompt_v2_comparison.json",
    output_path: str = "outputs/prompt_v2_1_experiment_results.json",
) -> dict:
    cache = torch.load(cache_path)
    
    model_name = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
    model = CLIPModel.from_pretrained(model_name, local_files_only=True).cpu().eval()
    
    with open(transcripts_path, "r", encoding="utf-8") as f:
        v2_comp = json.load(f)
    transcript_map = {r["id"]: r["transcript_pred"] for r in v2_comp["rows"]}
    
    fusion = GenreFusion()
    results = {}
    
    for cfg_name, cfg in CANDIDATE_CONFIGS.items():
        s_text = SPORTS_VARIANTS[cfg["sports"]]
        c_text = CHALLENGE_VARIANTS[cfg["challenge"]]
        genres, text_embeds = build_text_embeddings(model, processor, s_text, c_text)
        
        cfg_rows = []
        for sid, sample in cache.items():
            img_embeds = sample["img_embeds"]
            fc = sample["frame_count"]
            exp_cat = sample["expected_category"]
            exp_genres = sample["expected_genres"]
            
            with torch.inference_mode():
                sims = (img_embeds @ text_embeds.T).mean(dim=0).tolist()
                candidates = tuple(
                    GenreCandidate(g, max(0.0, min(1.0, (score + 1.0) / 2.0)))
                    for g, score in zip(genres, sims)
                )
            
            vis_pred = gate_category_aware_margin(candidates, fc, min_score=0.60, min_margin=0.005)
            vis_genre_pred = gate_genre_margin(candidates, fc, min_score=0.60, min_margin=0.005)
            
            t_info = transcript_map[sid]
            t_pred = GenrePrediction(
                VideoGenre(t_info["genre"]),
                t_info["confidence"],
                ("transcript:hybrid",),
            )
            fused = fusion.fuse(t_pred, vis_pred)
            
            ranked_cands = sorted(candidates, key=lambda c: (-c.score, c.genre.value))
            top1_cand = ranked_cands[0]
            top1_cat = genre_to_content_category(top1_cand.genre).value
            
            cats_ranked = []
            for c in ranked_cands:
                cat_val = genre_to_content_category(c.genre).value
                if cat_val not in cats_ranked:
                    cats_ranked.append(cat_val)
            correct_cat_rank = (cats_ranked.index(exp_cat) + 1) if exp_cat in cats_ranked else 99
            
            vis_cat = genre_to_content_category(vis_pred.genre).value
            vis_genre = vis_pred.genre.value
            
            content_cat_hit = (vis_cat == exp_cat)
            accepted_known_cat_hit = (vis_cat == exp_cat and vis_genre != "unknown")
            genre_hit = (vis_genre in exp_genres)
            high_conf_err = (vis_genre != "unknown" and vis_cat != exp_cat and vis_pred.confidence >= 0.60)
            
            top_cat_obj = genre_to_content_category(top1_cand.genre)
            diff_comp = next((c for c in ranked_cands[1:] if genre_to_content_category(c.genre) is not top_cat_obj), None)
            cat_margin = (top1_cand.score - diff_comp.score) if diff_comp else top1_cand.score
            genre_margin = (top1_cand.score - ranked_cands[1].score) if len(ranked_cands) > 1 else top1_cand.score
            
            ch_score = next((c.score for c in candidates if c.genre == VideoGenre.CHALLENGE), 0.0)
            sp_score = next((c.score for c in candidates if c.genre == VideoGenre.SPORTS_HIGHLIGHT), 0.0)
            
            cfg_rows.append({
                "id": sid,
                "split": sample["split"],
                "expected_category": exp_cat,
                "expected_genres": exp_genres,
                "frame_count": fc,
                "top1_cand": {"genre": top1_cand.genre.value, "category": top1_cat, "score": top1_cand.score},
                "candidates_top5": [
                    {"genre": c.genre.value, "category": genre_to_content_category(c.genre).value, "score": c.score}
                    for c in ranked_cands[:5]
                ],
                "challenge_score": ch_score,
                "sports_highlight_score": sp_score,
                "diff_category_competitor": {
                    "genre": diff_comp.genre.value if diff_comp else "none",
                    "category": genre_to_content_category(diff_comp.genre).value if diff_comp else "none",
                    "score": diff_comp.score if diff_comp else 0.0,
                },
                "category_aware_margin": cat_margin,
                "genre_margin": genre_margin,
                "visual_pred": {
                    "genre": vis_genre,
                    "category": vis_cat,
                    "confidence": vis_pred.confidence,
                    "evidence": list(vis_pred.evidence),
                },
                "fused_pred": {
                    "genre": fused.genre.value,
                    "category": fused.category.value,
                    "confidence": fused.confidence,
                    "evidence": list(fused.evidence),
                },
                "content_cat_hit": content_cat_hit,
                "accepted_known_cat_hit": accepted_known_cat_hit,
                "genre_hit": genre_hit,
                "high_conf_error": high_conf_err,
                "pre_gating_top1_cat_hit": (top1_cat == exp_cat),
                "pre_gating_top3_cat_hit": (exp_cat in cats_ranked[:3]),
                "correct_cat_rank": correct_cat_rank,
            })
            
        results[cfg_name] = cfg_rows

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {out_p}")
    return results


if __name__ == "__main__":
    run_experiment()
