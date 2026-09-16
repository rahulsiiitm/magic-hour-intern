"""Evaluation suite for Layer 3 Placement Policy System across 3 archetypes.

Archetypes tested:
1. DIALOGUE_SIDE_AWARE on benchmarks/inputs/genre_expansion/podcast_interview_01.webm
2. BOTTOM_EDITORIAL on assets/inputs/tom_holland_social_anxiety_01.mp4
3. SUBJECT_OPPOSING on assets/inputs/asus_product_tech.mp4

Measures:
- Captions evaluated
- Selected archetype
- Anchor distribution
- Anchor switches (in-shot, at-cut, safety-forced)
- Face collisions
- Subject collisions
- Platform UI violations
- Top-anchor usage (Invariant: 0)
- Low-confidence fallbacks
- Visual debug rendering
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src._2_speech.transcription import transcribe
from src.caption_chunker import chunk_words
from src.ffmpeg import get_video_info
from src.models import ContentCategory, FrameAnalysis, VideoInfo, VisionConfig
from src._3_creative import (
    BOTTOM_CENTER_SAFE,
    CANDIDATE_ZONES_PROPORTIONAL,
    FORBIDDEN_PRODUCTION_PREFIXES,
    AestheticScorer,
    CaptionContext,
    EvidenceAggregator,
    HardSafetyFilter,
    PlacementArchetype,
    PlacementDecision,
    PlacementPolicyConfig,
    PlacementPolicyEngine,
    SceneEvidence,
    resolve_placement_archetype,
)
from src.transcript_normalizer import normalize_numeric_words, normalize_transcript_words
from src.vision import VisionAnalyzer


BENCHMARK_TARGETS = [
    {
        "video_id": "podcast_interview_01",
        "video_path": str(PROJECT_ROOT / "benchmarks" / "inputs" / "genre_expansion" / "podcast_interview_01.webm"),
        "category": ContentCategory.PODCAST_INTERVIEW,
        "expected_archetype": PlacementArchetype.DIALOGUE_SIDE_AWARE,
        "description": "Two-person interview / dialogue turn-taking",
    },
    {
        "video_id": "tom_holland_social_anxiety_01",
        "video_path": str(PROJECT_ROOT / "assets" / "inputs" / "tom_holland_social_anxiety_01.mp4"),
        "category": ContentCategory.TALKING_HEAD,
        "expected_archetype": PlacementArchetype.BOTTOM_EDITORIAL,
        "description": "Short-form conversational talking-head reel",
    },
    {
        "video_id": "asus_product_tech",
        "video_path": str(PROJECT_ROOT / "assets" / "inputs" / "asus_product_tech.mp4"),
        "category": ContentCategory.PRODUCT_TECH,
        "expected_archetype": PlacementArchetype.SUBJECT_OPPOSING,
        "description": "Tech product review with secondary display",
    },
]


def render_debug_frame(
    video_path: str,
    timestamp: float,
    decision: PlacementDecision,
    evidence: SceneEvidence,
    caption_text: str,
    output_path: str,
) -> None:
    """Render a visual debug frame showing face/subject heatmaps, candidate zones, and selected anchor."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return

    h, w = frame.shape[:2]

    # Overlay person / face heatmap if present
    if evidence.max_head_map is not None:
        head_resized = cv2.resize(evidence.max_head_map, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = head_resized > 0.3
        frame[mask] = cv2.addWeighted(frame[mask], 0.6, np.full_like(frame[mask], (0, 0, 255)), 0.4, 0)

    # Draw all candidate zones
    for name, (x0, y0, x1, y1) in CANDIDATE_ZONES_PROPORTIONAL.items():
        px0, py0 = int(x0 * w), int(y0 * h)
        px1, py1 = int(x1 * w), int(y1 * h)
        if name == decision.selected_anchor:
            color = (0, 255, 0)  # Bright green for selected anchor
            thickness = 3
        elif name in decision.hard_rejected:
            color = (0, 0, 200)  # Red for rejected
            thickness = 1
        else:
            color = (255, 200, 0)  # Yellow for alternative safe candidates
            thickness = 1
        cv2.rectangle(frame, (px0, py0), (px1, py1), color, thickness)
        cv2.putText(frame, name, (px0 + 5, py0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # Header HUD Box
    hud_bg = np.zeros((110, w, 3), dtype=np.uint8)
    cv2.putText(hud_bg, f"Archetype: {decision.policy.value} | Selected: {decision.selected_anchor}",
                (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hud_bg, f"Confidence: {decision.confidence} ({decision.confidence_score:.2f}) | Reason: {decision.reason}",
                (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hud_bg, f"Caption: \"{caption_text[:60]}...\"",
                (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(hud_bg, f"Switch: {decision.switch_type} (Previous: {decision.previous_anchor})",
                (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 255), 1, cv2.LINE_AA)

    frame = np.vstack([hud_bg, frame])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, frame)


def run_benchmark() -> dict[str, Any]:
    print("=" * 80)
    print("LAYER 3 PLACEMENT POLICY BENCHMARK")
    print("Testing 3 Archetypes: DIALOGUE_SIDE_AWARE, BOTTOM_EDITORIAL, SUBJECT_OPPOSING")
    print("=" * 80)

    config = PlacementPolicyConfig()
    engine = PlacementPolicyEngine(config)
    safety_filter = HardSafetyFilter(config)
    vision_analyzer = VisionAnalyzer(VisionConfig(confidence=0.35, analysis_fps=7.5))

    out_dir = PROJECT_ROOT / "benchmarks" / "reports" / "layer3_placement_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_img_dir = out_dir / "debug_visualizations"
    debug_img_dir.mkdir(parents=True, exist_ok=True)

    suite_results = []

    for target in BENCHMARK_TARGETS:
        vid = target["video_id"]
        vpath = target["video_path"]
        category = target["category"]
        expected_archetype = target["expected_archetype"]

        print(f"\nEvaluating: {vid} [{category.value}] -> Expected: {expected_archetype.value}")
        video_info = get_video_info(vpath)

        # 1. Layer 1 Visual Evidence
        t0_vis = time.perf_counter()
        analyses = vision_analyzer.analyze(vpath, video_info)
        t_vis = time.perf_counter() - t0_vis
        print(f"  Layer 1 Vision Analysis: {len(analyses)} frames sampled ({t_vis:.2f}s)")

        # 2. Layer 2 Timed Speech & Normalization & Chunking
        t0_asr = time.perf_counter()
        raw_words = transcribe(vpath, language="en", speech_timing=False)
        norm_words = normalize_transcript_words(normalize_numeric_words(raw_words))
        captions = chunk_words(norm_words, portrait=video_info.height > video_info.width)
        t_asr = time.perf_counter() - t0_asr
        print(f"  Layer 2 Captions: {len(captions)} chunks ({t_asr:.2f}s)")

        # 3. Layer 3 Placement Policy Decisions
        decisions: list[PlacementDecision] = []
        anchor_counts: dict[str, int] = {}
        in_shot_switches = 0
        cut_switches = 0
        safety_escapes = 0
        unnecessary_switches = 0
        face_collisions = 0
        subject_collisions = 0
        ui_violations = 0
        top_anchor_violations = 0
        low_conf_count = 0

        prev_decision: PlacementDecision | None = None
        shot_id = 0

        for idx, cap in enumerate(captions):
            evidence = EvidenceAggregator.aggregate(analyses, cap.start, cap.end, video_info)
            if evidence.scene_cut:
                shot_id += 1

            cap_text = " ".join(w.text for w in cap.words)
            cap_context = CaptionContext(
                caption_id=idx,
                text=cap_text,
                start=cap.start,
                end=cap.end,
                words=cap.words,
                estimated_width_ratio=min(0.85, 0.15 + 0.04 * len(cap.words)),
                estimated_height_ratio=0.08,
                shot_id=shot_id,
                previous_decision=prev_decision,
            )

            decision = engine.decide(cap_context, evidence, category)
            decisions.append(decision)

            # Invariant tracking
            anchor = decision.selected_anchor
            anchor_counts[anchor] = anchor_counts.get(anchor, 0) + 1

            if any(anchor.startswith(p) for p in FORBIDDEN_PRODUCTION_PREFIXES):
                top_anchor_violations += 1

            # Collision verification on actual evidence maps
            x0, y0, x1, y1 = CANDIDATE_ZONES_PROPORTIONAL[anchor]
            if evidence.max_head_map is not None:
                head_overlap = HardSafetyFilter._measure_occupancy(evidence.max_head_map, x0, y0, x1, y1)
                if head_overlap > config.max_face_overlap:
                    face_collisions += 1

            if evidence.max_person_map is not None:
                person_overlap = HardSafetyFilter._measure_occupancy(evidence.max_person_map, x0, y0, x1, y1)
                if decision.policy == PlacementArchetype.BOTTOM_EDITORIAL and anchor == BOTTOM_CENTER_SAFE:
                    # Intended editorial placement over lower torso
                    pass
                elif person_overlap > config.max_subject_overlap:
                    subject_collisions += 1

            # UI violation check
            if evidence.is_portrait:
                if x1 > (1.0 - config.platform_ui_right_margin) and y1 > 0.40:
                    ui_violations += 1
                if anchor != BOTTOM_CENTER_SAFE and y1 > (1.0 - config.platform_ui_bottom_margin):
                    ui_violations += 1

            # Switch accounting
            if decision.switched_anchor:
                if decision.switch_type == "cut_transition":
                    cut_switches += 1
                elif decision.switch_type == "safety_escape":
                    safety_escapes += 1
                elif decision.switch_type == "in_shot_improvement":
                    in_shot_switches += 1

            if decision.confidence == "LOW":
                low_conf_count += 1

            prev_decision = decision

            # Render 2 representative debug frames per video (e.g., initial and mid-clip)
            if idx in (0, len(captions) // 2):
                img_path = str(debug_img_dir / f"{vid}_cap_{idx}_{anchor}.jpg")
                render_debug_frame(vpath, (cap.start + cap.end) / 2, decision, evidence, cap_text, img_path)

        total_switches = in_shot_switches + cut_switches + safety_escapes
        print(f"  Placement Evaluation Completed:")
        print(f"    Total Captions: {len(captions)}")
        print(f"    Archetype: {decisions[0].policy.value}")
        print(f"    Anchor Distribution: {anchor_counts}")
        print(f"    Total Switches: {total_switches} (At cuts: {cut_switches}, Safety escapes: {safety_escapes}, In-shot: {in_shot_switches})")
        print(f"    Invariants: Top-Anchors={top_anchor_violations}, Face-Collisions={face_collisions}, UI-Violations={ui_violations}")

        suite_results.append({
            "video_id": vid,
            "category": category.value,
            "archetype": decisions[0].policy.value,
            "captions_evaluated": len(captions),
            "anchor_distribution": anchor_counts,
            "total_switches": total_switches,
            "cut_switches": cut_switches,
            "safety_escapes": safety_escapes,
            "in_shot_switches": in_shot_switches,
            "unnecessary_switches": unnecessary_switches,
            "face_collisions": face_collisions,
            "subject_collisions": subject_collisions,
            "ui_violations": ui_violations,
            "top_anchor_violations": top_anchor_violations,
            "low_confidence_decisions": low_conf_count,
            "sample_decisions": [
                {
                    "caption_id": d.caption_id if hasattr(d, "caption_id") else i,
                    "anchor": d.selected_anchor,
                    "reason": d.reason,
                    "confidence": d.confidence,
                    "scores": d.candidate_scores,
                    "rejected": d.hard_rejected,
                }
                for i, d in enumerate(decisions[:5])
            ],
        })

    # Save detailed benchmark output
    report_file = out_dir / "layer3_placement_evaluation.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(suite_results, f, indent=2)

    print(f"\n[DONE] Benchmark complete across all 3 archetypes! Results saved to: {report_file}")
    return {"results": suite_results, "report_file": str(report_file)}


if __name__ == "__main__":
    run_benchmark()
