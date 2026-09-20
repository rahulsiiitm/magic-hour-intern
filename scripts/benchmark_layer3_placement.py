"""Evaluation suite for Layer 1 Visual Evidence & Layer 3 Placement Policy System.

Preserves the strict evaluation order:
A. Real face regions + semantic object channels (YuNet confidence sweep: 0.50, 0.70, 0.90)
B. Re-run Layer 3 benchmark across 3 archetypes
C. Resolution sweep: 160 / 240 / 320
D. Model capacity sweep: YOLO11n-seg vs YOLO11s-seg
E. Objective promotion based on placement safety and aesthetics rather than prettier masks

Key Invariants & Methodology:
- Ground-truth collision evaluation uses continuous normalized source-coordinate boxes (face_boxes, product_boxes),
  not discrete raster maps (avoiding raster resolution bias).
- Top/upper anchors are strictly forbidden (invariant = 0).
- Platform UI margins strictly guarded.
- Aesthetic scoring strongly penalizes product overlap and rewards opposing negative space.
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
from src.core.models import ContentCategory, FrameAnalysis, VideoInfo, VisionConfig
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
    measure_continuous_box_collision,
    resolve_placement_archetype,
)
from src.transcript_normalizer import normalize_numeric_words, normalize_transcript_words
from src._1_understanding.analysis_cache import AnalysisCache, build_analysis_manifest
from src.vision import VisionAnalyzer


def _clear_analysis_cache(video_path: str, config: VisionConfig) -> None:
    """Force a genuinely cold analysis for one benchmark input/configuration."""
    video_info = get_video_info(video_path)
    manifest = build_analysis_manifest(video_path, video_info, config)
    VisionAnalyzer.clear_memory_cache()
    AnalysisCache().clear(manifest.key)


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
        "description": "Tech product review with secondary display and laptop",
    },
]


def render_crisp_debug_frame(
    video_path: str,
    timestamp: float,
    decision: PlacementDecision,
    evidence: SceneEvidence,
    caption_text: str,
    output_path: str,
    config_name: str = "",
    debug_mode: str = "outline",
) -> None:
    """Render clean visual debug frame or asset preview without box clutter.

    Supported debug_mode values:
    - 'outline': (Default) Clean subject contour with subtle fill + anchor zone box
    - 'mask': Clean subject binary mask (white subject, black background)
    - 'cutout': Transparent BGRA cutout PNG asset
    - 'boxes': Engineering-only legacy bounding boxes for all detections
    """
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        return

    h, w = frame.shape[:2]

    # Mode 2: Pure subject mask
    if debug_mode == "mask":
        from src.vision import generate_subject_mask
        mask = generate_subject_mask(evidence.max_person_map, target_shape=(h, w))
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, mask)
        return

    # Mode 3: Transparent foreground cutout PNG
    if debug_mode == "cutout":
        from src.vision import generate_foreground_cutout
        cutout = generate_foreground_cutout(frame, evidence.max_person_map, feather_radius=5)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, cutout)
        return

    # Mode 1: Clean outline mode (DEFAULT)
    if debug_mode == "outline":
        from src.vision import generate_subject_outline
        display_frame = generate_subject_outline(
            frame,
            evidence.max_person_map,
            color=(0, 255, 255),  # Cyan-yellow contour
            thickness=2,
            fill_alpha=0.15,
        )
        # Highlight only the selected placement anchor cleanly (no box storm)
        sel_box = CANDIDATE_ZONES_PROPORTIONAL.get(decision.selected_anchor)
        if sel_box:
            sx0, sy0, sx1, sy1 = sel_box
            cv2.rectangle(
                display_frame,
                (int(round(sx0 * w)), int(round(sy0 * h))),
                (int(round(sx1 * w)), int(round(sy1 * h))),
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                display_frame,
                f"SELECTED: {decision.selected_anchor}",
                (int(round(sx0 * w)) + 8, int(round(sy0 * h)) + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
    else:
        # Mode 4: Legacy engineering boxes with temporal history distinction
        display_frame = frame.copy()

        def _compute_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float]) -> float:
            ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
            iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
            inter = iw * ih
            a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
            a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
            union = a1 + a2 - inter
            return inter / union if union > 0 else 0.0

        if evidence.all_face_boxes:
            # Cluster/deduplicate to find representative distinct face tracks
            rep_faces: list[tuple[float, float, float, float]] = []
            for b in evidence.all_face_boxes:
                if not any(_compute_iou(b, rb) > 0.40 for rb in rep_faces):
                    rep_faces.append(b)

            # Draw faint temporal history trail
            if len(evidence.all_face_boxes) > len(rep_faces):
                trail_layer = display_frame.copy()
                for (fx0, fy0, fx1, fy1) in evidence.all_face_boxes:
                    pfx0, pfy0 = int(round(fx0 * w)), int(round(fy0 * h))
                    pfx1, pfy1 = int(round(fx1 * w)), int(round(fy1 * h))
                    cv2.rectangle(trail_layer, (pfx0, pfy0), (pfx1, pfy1), (255, 255, 150), 1)
                cv2.addWeighted(trail_layer, 0.35, display_frame, 0.65, 0, display_frame)

            # Draw representative solid face boxes
            for (fx0, fy0, fx1, fy1) in rep_faces:
                pfx0, pfy0 = int(round(fx0 * w)), int(round(fy0 * h))
                pfx1, pfy1 = int(round(fx1 * w)), int(round(fy1 * h))
                cv2.rectangle(display_frame, (pfx0, pfy0), (pfx1, pfy1), (0, 255, 255), 2)
                cv2.putText(display_frame, "FACE", (pfx0 + 4, max(15, pfy0 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        if evidence.all_product_boxes:
            rep_prods: list[tuple[float, float, float, float]] = []
            for b in evidence.all_product_boxes:
                if not any(_compute_iou(b, rb) > 0.40 for rb in rep_prods):
                    rep_prods.append(b)

            if len(evidence.all_product_boxes) > len(rep_prods):
                prod_trail = display_frame.copy()
                for (px0, py0, px1, py1) in evidence.all_product_boxes:
                    ppx0, ppy0 = int(round(px0 * w)), int(round(py0 * h))
                    ppx1, ppy1 = int(round(px1 * w)), int(round(py1 * h))
                    cv2.rectangle(prod_trail, (ppx0, ppy0), (ppx1, ppy1), (255, 180, 255), 1)
                cv2.addWeighted(prod_trail, 0.35, display_frame, 0.65, 0, display_frame)

            for (px0, py0, px1, py1) in rep_prods:
                ppx0, ppy0 = int(round(px0 * w)), int(round(py0 * h))
                ppx1, ppy1 = int(round(px1 * w)), int(round(py1 * h))
                cv2.rectangle(display_frame, (ppx0, ppy0), (ppx1, ppy1), (255, 0, 255), 2)
                cv2.putText(display_frame, "PRODUCT", (ppx0 + 4, max(15, ppy0 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)

        for name, (x0, y0, x1, y1) in CANDIDATE_ZONES_PROPORTIONAL.items():
            px0, py0 = int(round(x0 * w)), int(round(y0 * h))
            px1, py1 = int(round(x1 * w)), int(round(y1 * h))
            if name == decision.selected_anchor:
                color = (0, 255, 0)
                thickness = 3
            elif name in decision.hard_rejected:
                color = (0, 0, 220)
                thickness = 1
            else:
                color = (255, 200, 0)
                thickness = 1
            cv2.rectangle(display_frame, (px0, py0), (px1, py1), color, thickness)
            cv2.putText(display_frame, name, (px0 + 5, py0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # Clean Header HUD Box
    hud_h = 110
    hud_bg = np.zeros((hud_h, w, 3), dtype=np.uint8)
    cv2.putText(hud_bg, f"Config: {config_name} | Mode: {debug_mode} | Anchor: {decision.selected_anchor} ({decision.policy.value})",
                (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hud_bg, f"Confidence: {decision.confidence} ({decision.confidence_score:.2f}) | Reason: {decision.reason}",
                (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hud_bg, f"Caption: \"{caption_text[:65]}...\"",
                (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(hud_bg, f"Faces Detected: {len(evidence.all_face_boxes)} | Products: {len(evidence.all_product_boxes)} | Switch: {decision.switch_type}",
                (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1, cv2.LINE_AA)

    combined = np.vstack([hud_bg, display_frame])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, combined)


def evaluate_run(
    target: dict[str, Any],
    vision_config: VisionConfig,
    policy_config: PlacementPolicyConfig,
    cached_captions: list | None = None,
    render_debug: bool = False,
    debug_dir: Path | None = None,
    config_label: str = "",
) -> dict[str, Any]:
    """Execute evaluation for one video target under a specific configuration."""
    vid = target["video_id"]
    vpath = target["video_path"]
    category = target["category"]
    video_info = get_video_info(vpath)

    analyzer = VisionAnalyzer(vision_config)
    engine = PlacementPolicyEngine(policy_config)

    # 1. Visual analysis
    t0_vis = time.perf_counter()
    analyses = analyzer.analyze(vpath, video_info)
    t_vis = time.perf_counter() - t0_vis

    # 2. Speech & captions (cached across runs for identical video)
    if cached_captions is None:
        raw_words = transcribe(vpath, language="en", speech_timing=False)
        norm_words = normalize_transcript_words(normalize_numeric_words(raw_words))
        captions = chunk_words(norm_words, portrait=video_info.height > video_info.width)
    else:
        captions = cached_captions

    # 3. Layer 3 Decisions & Continuous Geometry Evaluation
    decisions: list[PlacementDecision] = []
    anchor_counts: dict[str, int] = {}
    in_shot_switches = 0
    cut_switches = 0
    safety_escapes = 0
    top_anchor_violations = 0
    ui_violations = 0
    low_conf_count = 0

    # Continuous source-coordinate collisions (unbiased by raster resolution)
    true_face_collisions = 0
    true_product_collisions = 0
    raster_face_collisions = 0
    raster_subject_collisions = 0

    total_face_boxes_sampled = 0
    total_product_boxes_sampled = 0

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

        anchor = decision.selected_anchor
        anchor_counts[anchor] = anchor_counts.get(anchor, 0) + 1

        # Invariant: Forbidden top anchors
        if any(anchor.startswith(p) for p in FORBIDDEN_PRODUCTION_PREFIXES):
            top_anchor_violations += 1

        # Measure continuous source-coordinate collision truth (Correction 3)
        cand_box = CANDIDATE_ZONES_PROPORTIONAL[anchor]
        face_collided, _face_ov = measure_continuous_box_collision(
            cand_box, evidence.all_face_boxes, collision_threshold=0.05
        )
        if face_collided:
            true_face_collisions += 1

        prod_collided, _prod_ov = measure_continuous_box_collision(
            cand_box, evidence.all_product_boxes, collision_threshold=0.05
        )
        if prod_collided:
            true_product_collisions += 1

        total_face_boxes_sampled += len(evidence.all_face_boxes)
        total_product_boxes_sampled += len(evidence.all_product_boxes)

        # Raster map collision (for comparison)
        x0, y0, x1, y1 = cand_box
        if evidence.max_face_map is not None:
            occ = HardSafetyFilter._measure_occupancy(evidence.max_face_map, x0, y0, x1, y1)
            if occ > policy_config.max_face_overlap:
                raster_face_collisions += 1
        elif evidence.max_head_map is not None:
            occ = HardSafetyFilter._measure_occupancy(evidence.max_head_map, x0, y0, x1, y1)
            if occ > policy_config.max_face_overlap:
                raster_face_collisions += 1

        if evidence.max_person_map is not None:
            p_occ = HardSafetyFilter._measure_occupancy(evidence.max_person_map, x0, y0, x1, y1)
            if decision.policy == PlacementArchetype.BOTTOM_EDITORIAL and anchor == BOTTOM_CENTER_SAFE:
                pass
            elif p_occ > policy_config.max_subject_overlap:
                raster_subject_collisions += 1

        # UI violations
        if evidence.is_portrait:
            if x1 > (1.0 - policy_config.platform_ui_right_margin) and y1 > 0.40:
                ui_violations += 1
            if anchor != BOTTOM_CENTER_SAFE and y1 > (1.0 - policy_config.platform_ui_bottom_margin):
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

        # Render representative debug frame if requested
        if render_debug and debug_dir and idx in (0, len(captions) // 2):
            img_path = str(debug_dir / f"{vid}_{config_label}_cap_{idx}_{anchor}.jpg")
            render_crisp_debug_frame(
                vpath, (cap.start + cap.end) / 2, decision, evidence, cap_text, img_path, config_name=config_label
            )

    total_switches = in_shot_switches + cut_switches + safety_escapes

    return {
        "video_id": vid,
        "category": category.value,
        "archetype": decisions[0].policy.value,
        "captions_count": len(captions),
        "vision_time_s": t_vis,
        "sampled_frames_count": len(analyses),
        "anchor_distribution": anchor_counts,
        "total_switches": total_switches,
        "cut_switches": cut_switches,
        "safety_escapes": safety_escapes,
        "in_shot_switches": in_shot_switches,
        "true_face_collisions": true_face_collisions,
        "true_product_collisions": true_product_collisions,
        "raster_face_collisions": raster_face_collisions,
        "raster_subject_collisions": raster_subject_collisions,
        "ui_violations": ui_violations,
        "top_anchor_violations": top_anchor_violations,
        "low_confidence_decisions": low_conf_count,
        "total_face_boxes_sampled": total_face_boxes_sampled,
        "total_product_boxes_sampled": total_product_boxes_sampled,
        "captions": captions,
    }


def run_full_benchmark_suite() -> dict[str, Any]:
    print("=" * 90)
    print("LAYER 1 VISUAL EVIDENCE & LAYER 3 PLACEMENT POLICY BENCHMARK SUITE")
    print("=" * 90)

    out_dir = PROJECT_ROOT / "benchmarks" / "reports" / "layer3_placement_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "debug_visualizations"
    debug_dir.mkdir(parents=True, exist_ok=True)

    policy_config = PlacementPolicyConfig()

    # Pre-transcribe each clip once so caption chunks are 100% identical across all runs
    print("\n[Phase 0] Pre-transcribing audio for identical caption intervals across all runs...")
    cached_captions: dict[str, list] = {}
    for target in BENCHMARK_TARGETS:
        vid = target["video_id"]
        vpath = target["video_path"]
        vinfo = get_video_info(vpath)
        raw_words = transcribe(vpath, language="en", speech_timing=False)
        norm_words = normalize_transcript_words(normalize_numeric_words(raw_words))
        caps = chunk_words(norm_words, portrait=vinfo.height > vinfo.width)
        cached_captions[vid] = caps
        print(f"  {vid}: {len(caps)} captions")

    all_experiments: dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # Experiment 1: Baseline vs Real Face + Products & YuNet Confidence Sweep
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("EXPERIMENT 1: BASELINE VS REAL FACE + PRODUCTS (YuNet Conf: 0.50, 0.70, 0.90)")
    print("=" * 80)

    exp1_configs = {
        "Baseline_FakeFace": VisionConfig(
            model_name="yolo11n-seg.pt",
            map_long_side=160,
            face_detection=False,
            product_class_ids=(),
        ),
        "YuNet_Conf_0.50": VisionConfig(
            model_name="yolo11n-seg.pt",
            map_long_side=160,
            face_detection=True,
            face_confidence=0.50,
            product_class_ids=(62, 63, 64, 66, 67, 73),
        ),
        "YuNet_Conf_0.70": VisionConfig(
            model_name="yolo11n-seg.pt",
            map_long_side=160,
            face_detection=True,
            face_confidence=0.70,
            product_class_ids=(62, 63, 64, 66, 67, 73),
        ),
        "YuNet_Conf_0.90": VisionConfig(
            model_name="yolo11n-seg.pt",
            map_long_side=160,
            face_detection=True,
            face_confidence=0.90,
            product_class_ids=(62, 63, 64, 66, 67, 73),
        ),
    }

    exp1_results = {}
    for cfg_name, v_cfg in exp1_configs.items():
        print(f"\n--- Running Config: {cfg_name} ---")
        cfg_runs = []
        for target in BENCHMARK_TARGETS:
            _clear_analysis_cache(target["video_path"], v_cfg)
            res = evaluate_run(
                target, v_cfg, policy_config,
                cached_captions=cached_captions[target["video_id"]],
                render_debug=True, debug_dir=debug_dir, config_label=cfg_name,
            )
            # Remove captions object from JSON serialization
            res_serializable = {k: v for k, v in res.items() if k != "captions"}
            cfg_runs.append(res_serializable)
            print(f"  {res['video_id']}: Anchors={res['anchor_distribution']} | True Face Collisions={res['true_face_collisions']} | True Product Collisions={res['true_product_collisions']} | Switches={res['total_switches']} | Latency={res['vision_time_s']:.2f}s")
        exp1_results[cfg_name] = cfg_runs

    all_experiments["exp1_face_confidence_sweep"] = exp1_results

    # -----------------------------------------------------------------------
    # Experiment 2: Map Long Side Resolution Sweep (160 vs 240 vs 320)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("EXPERIMENT 2: OCCUPANCY MAP RESOLUTION SWEEP (160 vs 240 vs 320)")
    print("=" * 80)

    # Use selected YuNet confidence (0.70)
    exp2_configs = {
        "Res_160": VisionConfig(
            model_name="yolo11n-seg.pt",
            map_long_side=160,
            face_detection=True,
            face_confidence=0.70,
            product_class_ids=(62, 63, 64, 66, 67, 73),
        ),
        "Res_240": VisionConfig(
            model_name="yolo11n-seg.pt",
            map_long_side=240,
            face_detection=True,
            face_confidence=0.70,
            product_class_ids=(62, 63, 64, 66, 67, 73),
        ),
        "Res_320": VisionConfig(
            model_name="yolo11n-seg.pt",
            map_long_side=320,
            face_detection=True,
            face_confidence=0.70,
            product_class_ids=(62, 63, 64, 66, 67, 73),
        ),
    }

    exp2_results = {}
    for cfg_name, v_cfg in exp2_configs.items():
        print(f"\n--- Running Config: {cfg_name} ---")
        cfg_runs = []
        for target in BENCHMARK_TARGETS:
            _clear_analysis_cache(target["video_path"], v_cfg)
            res = evaluate_run(
                target, v_cfg, policy_config,
                cached_captions=cached_captions[target["video_id"]],
                render_debug=False, debug_dir=debug_dir, config_label=cfg_name,
            )
            res_serializable = {k: v for k, v in res.items() if k != "captions"}
            cfg_runs.append(res_serializable)
            print(f"  {res['video_id']}: Anchors={res['anchor_distribution']} | True Face Collisions={res['true_face_collisions']} | Switches={res['total_switches']} | Latency={res['vision_time_s']:.2f}s")
        exp2_results[cfg_name] = cfg_runs

    all_experiments["exp2_resolution_sweep"] = exp2_results

    # -----------------------------------------------------------------------
    # Experiment 3: YOLO Model Capacity Sweep (YOLO11n-seg vs YOLO11s-seg)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("EXPERIMENT 3: MODEL CAPACITY SWEEP (YOLO11n-seg vs YOLO11s-seg)")
    print("=" * 80)

    exp3_configs = {
        "YOLO11n_seg": VisionConfig(
            model_name="yolo11n-seg.pt",
            map_long_side=160,
            face_detection=True,
            face_confidence=0.70,
            product_class_ids=(62, 63, 64, 66, 67, 73),
        ),
        "YOLO11s_seg": VisionConfig(
            model_name="yolo11s-seg.pt",
            map_long_side=160,
            face_detection=True,
            face_confidence=0.70,
            product_class_ids=(62, 63, 64, 66, 67, 73),
        ),
    }

    exp3_results = {}
    for cfg_name, v_cfg in exp3_configs.items():
        print(f"\n--- Running Config: {cfg_name} ---")
        cfg_runs = []
        for target in BENCHMARK_TARGETS:
            _clear_analysis_cache(target["video_path"], v_cfg)
            res = evaluate_run(
                target, v_cfg, policy_config,
                cached_captions=cached_captions[target["video_id"]],
                render_debug=True, debug_dir=debug_dir, config_label=cfg_name,
            )
            res_serializable = {k: v for k, v in res.items() if k != "captions"}
            cfg_runs.append(res_serializable)
            print(f"  {res['video_id']}: Anchors={res['anchor_distribution']} | True Face Collisions={res['true_face_collisions']} | Products Detected={res['total_product_boxes_sampled']} | Latency={res['vision_time_s']:.2f}s")
        exp3_results[cfg_name] = cfg_runs

    all_experiments["exp3_model_capacity_sweep"] = exp3_results

    # Save complete JSON raw results
    json_path = out_dir / "layer1_and_layer3_comprehensive_evaluation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_experiments, f, indent=2)
    print(f"\n[DONE] Saved structured benchmark data to {json_path}")

    return all_experiments


if __name__ == "__main__":
    run_full_benchmark_suite()
