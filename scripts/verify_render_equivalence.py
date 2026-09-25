"""Verify post-cutover render equivalence against pre-cutover baseline across all 8 canonical benchmark videos."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.record_pre_cutover_baseline import state_to_dict
from scripts.run_creative_plan_shadow_benchmark import CANONICAL_BENCHMARKS
from src.core.models import LayoutConfig, PipelineConfig, StyleConfig
from src.pipeline import run_pipeline

def compare_states(pre_states, post_states, vid_id):
    mismatches = []
    if len(pre_states) != len(post_states):
        mismatches.append(f"State count mismatch: pre={len(pre_states)}, post={len(post_states)}")
        return mismatches

    for idx, (s1, s2) in enumerate(zip(pre_states, post_states)):
        # Timing check
        if s1["start"] != s2["start"] or s1["end"] != s2["end"]:
            mismatches.append(f"State {idx} timing delta: pre=({s1['start']}-{s1['end']}), post=({s2['start']}-{s2['end']})")
        # Text check
        if s1["text"] != s2["text"]:
            mismatches.append(f"State {idx} text mismatch: pre='{s1['text']}', post='{s2['text']}'")
        # Rendered words check
        w1 = s1["words"]
        w2 = s2["words"]
        if len(w1) != len(w2):
            mismatches.append(f"State {idx} word count: pre={len(w1)}, post={len(w2)}")
            continue

        for w_idx, (word1, word2) in enumerate(zip(w1, w2)):
            if word1["text"] != word2["text"]:
                mismatches.append(f"State {idx} word {w_idx} text: pre='{word1['text']}', post='{word2['text']}'")
            if word1["x"] != word2["x"] or word1["y"] != word2["y"]:
                mismatches.append(f"State {idx} word '{word1['text']}' position: pre=({word1['x']},{word1['y']}), post=({word2['x']},{word2['y']})")
            if word1["font_path"] != word2["font_path"]:
                mismatches.append(f"State {idx} word '{word1['text']}' font: pre={word1['font_path']}, post={word2['font_path']}")
            if word1["color"] != word2["color"]:
                mismatches.append(f"State {idx} word '{word1['text']}' color: pre={word1['color']}, post={word2['color']}")
            if word1["glow_alpha"] != word2["glow_alpha"]:
                mismatches.append(f"State {idx} word '{word1['text']}' glow_alpha: pre={word1['glow_alpha']}, post={word2['glow_alpha']}")
            if word1["scale"] != word2["scale"]:
                mismatches.append(f"State {idx} word '{word1['text']}' scale: pre={word1['scale']}, post={word2['scale']}")
            if word1["opacity"] != word2["opacity"]:
                mismatches.append(f"State {idx} word '{word1['text']}' opacity: pre={word1['opacity']}, post={word2['opacity']}")

    return mismatches

def main():
    base_dir = REPO_ROOT / "benchmarks" / "baseline_states"
    all_results = {}
    total_mismatches = 0
    total_states_checked = 0

    print("=" * 80)
    print("PHASE 2E STAGE 3: POST-CUTOVER RENDER EQUIVALENCE VERIFICATION")
    print("=" * 80)

    for item in CANONICAL_BENCHMARKS:
        vid_id = item["id"]
        vid_path = str(item["path"])
        pre_file = base_dir / f"{vid_id}_pre_cutover.json"
        if not pre_file.is_file():
            print(f"ERROR: Missing baseline for {vid_id}")
            continue

        with open(pre_file, "r", encoding="utf-8") as f:
            pre_states = json.load(f)

        captured_states = []
        captured_diag = []

        def fake_compose(*args, **kwargs):
            captured_states.extend(kwargs.get("states", []))
            return "out.mp4"

        cfg = PipelineConfig(
            input_video=vid_path,
            output_video="out.mp4",
            style=StyleConfig(),
            layout=LayoutConfig(),
            style_v3=True,
            dynamic_captions=True,
            creative_style=True,
        )

        with patch("src.pipeline.compose", side_effect=fake_compose):
            res = run_pipeline(cfg)

        post_states = [state_to_dict(s) for s in captured_states]
        mismatches = compare_states(pre_states, post_states, vid_id)
        total_mismatches += len(mismatches)
        total_states_checked += len(post_states)

        status = "PASS (EXACT)" if len(mismatches) == 0 else f"FAIL ({len(mismatches)} mismatches)"
        print(f"{vid_id:45s} | States: {len(post_states):4d} | Status: {status}")
        if mismatches:
            for m in mismatches[:5]:
                print(f"    - {m}")
            if len(mismatches) > 5:
                print(f"    ... and {len(mismatches) - 5} more")

        all_results[vid_id] = {
            "states_count": len(post_states),
            "equivalent": len(mismatches) == 0,
            "mismatches_count": len(mismatches),
            "sample_mismatches": mismatches[:10],
        }

    print("=" * 80)
    print(f"TOTAL STATES VERIFIED: {total_states_checked}")
    print(f"TOTAL MISMATCHES: {total_mismatches}")
    print(f"OVERALL STATUS: {'PASS - 100% RENDER EQUIVALENT' if total_mismatches == 0 else 'FAIL'}")
    print("=" * 80)

    # Save report
    rep_path = REPO_ROOT / "benchmarks" / "reports" / "phase_2e_stage3_render_equivalence_report.json"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved equivalence report to {rep_path}")

if __name__ == "__main__":
    main()
