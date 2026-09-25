"""Run Phase 2E Stage 2 CreativePlanCompiler Shadow Benchmark across canonical videos.

Executes canonical Layer 0-4 pipeline on assets/inputs/ videos with
creative_plan_shadow=True, comparing old runtime decisions to compiled
CreativePlan across:
- timing & speech truth
- semantic spans
- treatments
- typography
- visual style & glow
- placement
- motion & sequence modulation
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.core.models import LayoutConfig, PipelineConfig, StyleConfig
from src.pipeline import run_pipeline

CANONICAL_BENCHMARKS = [
    {
        "id": "asus_product_tech",
        "path": REPO_ROOT / "assets" / "inputs" / "asus_product_tech.mp4",
        "genre": "product_tech",
        "aspect": "portrait",
    },
    {
        "id": "dying_father_promise_story_clip",
        "path": REPO_ROOT / "assets" / "inputs" / "dying_father_promise_story_clip.mp4",
        "genre": "cinematic_story",
        "aspect": "portrait",
    },
    {
        "id": "smriti_mandhana_emotions_interview_clip",
        "path": REPO_ROOT / "assets" / "inputs" / "smriti_mandhana_emotions_interview_clip.mp4",
        "genre": "podcast_interview",
        "aspect": "landscape",
    },
    {
        "id": "you_are_not_lazy_motivation_clip",
        "path": REPO_ROOT / "assets" / "inputs" / "you_are_not_lazy_motivation_clip.mp4",
        "genre": "motivation",
        "aspect": "landscape",
    },
    {
        "id": "how_to_speak_better_clip",
        "path": REPO_ROOT / "assets" / "inputs" / "how_to_speak_better_clip.mp4",
        "genre": "educational",
        "aspect": "landscape",
    },
    {
        "id": "psychology_of_discipline_clip",
        "path": REPO_ROOT / "assets" / "inputs" / "psychology_of_discipline_clip.mp4",
        "genre": "educational",
        "aspect": "landscape",
    },
    {
        "id": "breaking_habits_neural_trick_clip",
        "path": REPO_ROOT / "assets" / "inputs" / "breaking_habits_neural_trick_clip.mp4",
        "genre": "educational",
        "aspect": "landscape",
    },
    {
        "id": "tom_holland_social_anxiety_01",
        "path": REPO_ROOT / "assets" / "inputs" / "tom_holland_social_anxiety_01.mp4",
        "genre": "podcast_interview",
        "aspect": "landscape",
    },
]


def run_benchmark():
    print("=" * 80)
    print("PHASE 2E STAGE 2: CANONICAL BENCHMARK SHADOW COMPILATION PASS")
    print("=" * 80)

    results = []
    total_captions = 0
    total_words = 0
    total_mismatches = 0

    # Mock video encoding to focus benchmarking on Layer 0-4 planning intelligence
    with patch("src.pipeline.compose", return_value="out.mp4"):
        for item in CANONICAL_BENCHMARKS:
            vid_path = item["path"]
            vid_id = item["id"]

            if not vid_path.is_file():
                print(f"[SKIP] Video not found: {vid_path}")
                continue

            print(f"\nEvaluating {vid_id} ({item['genre']}, {item['aspect']})...")
            start_t = time.perf_counter()

            captured_diag = []
            config = PipelineConfig(
                input_video=vid_path,
                output_video=REPO_ROOT / "outputs" / f"shadow_{vid_id}.mp4",
                style=StyleConfig(),
                layout=LayoutConfig(),
                style_v3=True,
                dynamic_captions=True,
                phrase_aware_chunking=True,
                creative_plan_shadow=True,
                caption_diagnostics=False,
            )

            try:
                run_pipeline(config, diagnostics_callback=captured_diag.append)
                elapsed = time.perf_counter() - start_t

                shadow_report = None
                diag_dict = {}
                if captured_diag:
                    d = captured_diag[0]
                    diag_dict = d.creative_diagnostics if hasattr(d, "creative_diagnostics") else {}
                    shadow_report = diag_dict.get("creative_plan_shadow")

                if not shadow_report:
                    print(f"  [ERROR] No shadow report generated in diagnostics!")
                    continue

                is_equiv = shadow_report.get("is_equivalent", False)
                captions_cnt = shadow_report.get("captions_compared", 0)
                mismatches = shadow_report.get("mismatches", [])
                summary = shadow_report.get("summary", {})

                total_captions += captions_cnt
                total_mismatches += len(mismatches)

                status = "PASS (EXACT)" if is_equiv else f"FAIL ({len(mismatches)} mismatches)"
                print(f"  Status: {status} in {elapsed:.2f}s")
                print(f"  Captions Compared: {captions_cnt}")
                print(f"  Summary: {summary}")

                if mismatches:
                    print(f"  Mismatches:")
                    for m in mismatches[:5]:
                        print(f"    - [{m.get('category')}] {m.get('field_name')}: {m.get('details')}")

                results.append({
                    "video_id": vid_id,
                    "genre": item["genre"],
                    "aspect": item["aspect"],
                    "elapsed_sec": round(elapsed, 2),
                    "captions_compared": captions_cnt,
                    "is_equivalent": is_equiv,
                    "mismatches_count": len(mismatches),
                    "summary": summary,
                })

            except Exception as exc:
                print(f"  [EXCEPTION] Failed during pipeline execution: {exc}")
                import traceback
                traceback.print_exc()

    print("\n" + "=" * 80)
    print("CANONICAL BENCHMARK SHADOW RESULTS SUMMARY")
    print("=" * 80)
    print(f"Total Videos Evaluated: {len(results)}")
    print(f"Total Captions Compared: {total_captions}")
    print(f"Total Mismatches Across All Benchmarks: {total_mismatches}")
    print("-" * 80)
    for r in results:
        print(f"  {r['video_id']:<45} | Captions: {r['captions_compared']:<3} | Equivalent: {r['is_equivalent']!s:<5} | Mismatches: {r['mismatches_count']}")
    print("=" * 80)

    # Save summary report
    out_file = REPO_ROOT / "benchmarks" / "reports" / "phase_2e_stage2_shadow_equivalence_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved benchmark report to {out_file}")


if __name__ == "__main__":
    run_benchmark()
