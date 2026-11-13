"""Production orchestration, replay provenance, diagnostics, and bounded visual review."""
import base64
from dataclasses import asdict, replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import time

from .context import sample_frames
from .contracts import VERSION, ANCHORS, Treatment, VideoDirection, parse_observations, number
from .planner import DATA_RULE, TREATMENT_PROMPT, plan_creative
from .provider import LocalJsonProvider, PlanningUnavailable
from .rendering import apply_treatments
from ...creative_context import CreativeContext
from ...._4_layout.layout import LayoutEngine, POSITION_ANCHORS
from ....core.models import Placement, PlacementPlan


def fingerprint(path, plans):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    digest.update(json.dumps([[(w.text, w.start, w.end) for w in p.caption.words] for p in plans]).encode())
    return digest.hexdigest()


def fixed_placements(plans, video, base, layout):
    engine = LayoutEngine(video, base, layout)
    result = []
    name = layout.position
    if name not in POSITION_ANCHORS or name in ("top", "upper"):
        name = "bottom-center-safe"
    for plan in plans:
        width, height = engine.measure_dynamic_caption(plan)
        x = (video.width - width) // 2
        y = round(video.height * POSITION_ANCHORS[name] - height / 2)
        result.append(PlacementPlan(plan, Placement(name, x, y, width, height)))
    return result


def review_frames(path, video, plans, states, applied, base, limit=4):
    """Review the actual overlay on source frames, not just planned text."""
    import cv2
    from PIL import Image
    from ...._5_render.renderer import SubtitleRenderer
    from magic_hour_subtitles._0_media.frames import open_video_capture
    cap = open_video_capture(path)
    result, ids = [], []
    renderer = SubtitleRenderer(video, base)
    if not applied:
        return result, ids
    if len(applied) <= limit:
        sampled_indices = list(applied)
    else:
        # Deterministically sample captions distributed across the video
        step = (len(applied) - 1) / (limit - 1)
        sampled_indices = []
        seen = set()
        for i in range(limit):
            idx = applied[round(i * step)]
            if idx not in seen:
                seen.add(idx)
                sampled_indices.append(idx)
    try:
        for index in sampled_indices:
            plan = plans[index]
            candidates = [s for s in states if plan.caption.start <= s.start < plan.caption.end]
            if not candidates:
                continue
            state = candidates[-1]
            cap.set(cv2.CAP_PROP_POS_MSEC, state.start * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
            image.alpha_composite(renderer.render(state))
            image.thumbnail((640, 640))
            buffer = BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=80)
            result.append("data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode())
            ids.append(index)
    finally:
        cap.release()
    return result, ids


def _finalize_diagnostics(report, plans, validation=None):
    """Ensure every requested caption has a structured diagnostic entry and machine-readable summary."""
    diags = report.get("caption_diagnostics")
    if not diags:
        err = report.get("error")
        diags = []
        for i in range(len(plans)):
            diags.append({
                "caption_id": i,
                "planner_status": "batch_failure" if err else ("valid" if report.get("status") == "replay" else "missing_from_model_response"),
                "error": err,
            })
    val_applied = set(validation.get("applied", [])) if validation else set()
    val_rejected = {r["caption_id"]: r for r in validation.get("rejected", []) if "caption_id" in r} if validation else {}

    for d in diags:
        cid = d.get("caption_id")
        if cid in val_applied:
            d["validation_status"] = "applied"
            d["final_status"] = "creative"
        elif cid in val_rejected:
            d["validation_status"] = "rejected"
            d["validation_error"] = val_rejected[cid].get("error", "")
            d["validation_rejection_type"] = val_rejected[cid].get("rejection_type", "other")
            d["final_status"] = "deterministic_fallback"
        else:
            d["validation_status"] = "skipped"
            d["final_status"] = "deterministic_fallback"

    total_req = len(plans)
    planner_counts = {}
    for d in diags:
        st = d.get("planner_status", "unknown")
        planner_counts[st] = planner_counts.get(st, 0) + 1

    val_counts = {
        "applied": len(val_applied),
        "rejected": len(val_rejected),
        "by_rejection_type": {},
    }
    if validation:
        for r in validation.get("rejected", []):
            rtype = r.get("rejection_type", "other")
            val_counts["by_rejection_type"][rtype] = val_counts["by_rejection_type"].get(rtype, 0) + 1

    creative_count = sum(1 for d in diags if d.get("final_status") == "creative")
    fallback_count = sum(1 for d in diags if d.get("final_status") == "deterministic_fallback")

    report["caption_diagnostics"] = diags
    report["planner_diagnostics"] = diags
    report["summary"] = {
        "requested": total_req,
        "planner": planner_counts,
        "validation": val_counts,
        "final": {
            "creative": creative_count,
            "deterministic_fallback": fallback_count,
        },
    }
    report["applied_count"] = creative_count
    report["fallback_count"] = fallback_count


def run_contextual_planning(config, path, video, plans, states, placements, base, layout,
                            *, analyses=(), category=None, content_profile=None,
                            audio_cues=None, notify=None,
                            creative_context: CreativeContext | None = None):
    if creative_context is not None:
        analyses = (
            creative_context.analysis.frame_analysis
            if creative_context.analysis is not None
            else ()
        )
        content_profile = (
            asdict(creative_context.content_profile)
            if creative_context.content_profile is not None
            else None
        )
    started = time.monotonic()
    baseline_states, baseline_placements = states, placements
    report = {"version": VERSION, "status": "fallback"}
    output = Path(config.output_video)
    directory = output.parent / (output.stem + ".creative")
    provider = None
    validation = None
    try:
        identity = fingerprint(path, plans)
        placements = placements or fixed_placements(plans, video, base, layout)
        anchors = list(ANCHORS)
        if config.creative_plan:
            saved = json.loads(Path(config.creative_plan).read_text(encoding="utf-8"))
            if saved["version"] != VERSION or saved["fingerprint"] != identity:
                raise ValueError("Replay plan does not match source video and caption timeline")
            direction = VideoDirection.parse(saved["direction"])
            stored_observations = saved.get("observations", [])
            samples = []
            for observation in stored_observations:
                sample = dict(timestamp=number(observation["timestamp"], 0, video.duration))
                if "scene_start" in observation or "scene_end" in observation:
                    start = number(observation["scene_start"], 0, video.duration)
                    end = number(observation["scene_end"], start, video.duration)
                    if not start <= sample["timestamp"] < end:
                        raise ValueError("Invalid replay scene interval")
                    sample.update(scene_start=start, scene_end=end)
                samples.append(sample)
            # Evidence IDs are diagnostic; normalize saved observations locally.
            observations = parse_observations({"observations": [dict(o, frame_id=i)
                for i,o in enumerate(stored_observations)]}, samples)
            treatments = {}
            for row in saved["treatments"]:
                try:
                    treatment = Treatment.parse(row, plans, direction, {o["frame_id"] for o in observations})
                    if treatment.caption_id in treatments:
                        raise ValueError("Duplicate caption in replay")
                    treatments[treatment.caption_id] = treatment
                except (ValueError, KeyError, TypeError) as exc:
                    report.setdefault("rejected", []).append(dict(stage="replay", error=str(exc)))
            report.update(status="replay", direction=asdict(direction))
        else:
            provider = LocalJsonProvider(
                directory / "cache",
                model=config.creative_local_model,
                vision_model=config.creative_local_vision_model,
            )
            if hasattr(provider, "check_availability"):
                provider.check_availability()
            samples = []
            if config.ai_vision and provider.vision_model:
                if notify:
                    notify("Sampling visual context")
                samples = sample_frames(path, video, analyses)
            if notify:
                notify("Planning contextual captions")
            if audio_cues is None and config.prosody_enabled:
                from ...._2_speech.prosody import extract_audio_prosody
                try:
                    audio_cues = [asdict(cue) for cue in extract_audio_prosody(path, plans)]
                except (OSError, RuntimeError, ValueError) as exc:
                    report["audio_fallback"] = str(exc)
            audio_cues = audio_cues or []
            treatments, planning = plan_creative(provider, plans, video, samples=samples,
                                                  category=category or getattr(config.content_category, "value", None),
                                                  content_profile=content_profile,
                                                  allowed_anchors=anchors, audio_cues=audio_cues)
            report.update(planning)
            observations = report.get("observations", [])
        if not treatments:
            _finalize_diagnostics(report, plans, validation=None)
            return baseline_states, baseline_placements, report
        states, placements, validation = apply_treatments(
            plans, treatments, baseline_states, placements, video, base, layout,
            manual_style=config.caption_style_preset is not None, observations=observations, analyses=analyses)
        report["validation"] = validation
        if config.ai_review and provider is not None and provider.vision_model and validation["applied"]:
            if notify:
                notify("Reviewing rendered captions")
            images, ids = review_frames(path, video, plans, states, validation["applied"], base)
            if images:
                try:
                    review = provider.request("review", DATA_RULE +
                        "Review rendered captions for readability, distracting styling, and overlap. Return {flagged:[caption IDs requiring repair]}. Only use supplied IDs. Do not flag merely because you prefer another aesthetic.",
                        {"caption_ids": ids}, images)
                    flagged = review["flagged"]
                    if not isinstance(flagged, list) or any(type(i) is not int or i not in ids for i in flagged):
                        raise ValueError("Invalid review IDs")
                    report["review"] = {"reviewed": ids, "flagged": flagged}
                    # A single repair attempt. If it fails, retain baseline for
                    # flagged captions rather than accepting a known failed review.
                    if flagged:
                        previous_proposals = [asdict(treatments[i]) for i in flagged]
                        for index in flagged:
                            treatments.pop(index, None)
                        direction = VideoDirection.parse(report["direction"])
                        try:
                            repaired = provider.request("repair", TREATMENT_PROMPT + " Repair these visually flagged captions conservatively.",
                                dict(direction=asdict(direction), allowed_anchors=anchors,
                                     target_ids=flagged, previous_proposals=previous_proposals,
                                      captions=[dict(caption_id=i, word_count=len(plans[i].caption.words),
                                                     indexed_words=[f"{idx}:{w.text}" for idx, w in enumerate(plans[i].caption.words)])
                                                for i in flagged]),
                                [images[ids.index(i)] for i in flagged])
                            for row in repaired.get("treatments", [])[:len(flagged)]:
                                try:
                                    candidate = Treatment.parse(row, plans, direction, set())
                                    if candidate.caption_id in flagged:
                                        treatments[candidate.caption_id] = candidate
                                except (ValueError, KeyError, TypeError) as exc:
                                    report.setdefault("rejected", []).append(dict(stage="repair", error=str(exc)))
                        except (PlanningUnavailable, ValueError, KeyError, TypeError) as exc:
                            report["repair_error"] = str(exc)
                        states, placements, validation = apply_treatments(
                            plans, treatments, baseline_states, baseline_placements or fixed_placements(plans, video, base, layout),
                            video, base, layout, manual_style=config.caption_style_preset is not None,
                            observations=observations, analyses=analyses)
                        report["validation"] = validation
                except (PlanningUnavailable, ValueError, KeyError, TypeError) as exc:
                    report["review_error"] = str(exc)
        _finalize_diagnostics(report, plans, validation=validation)
        report["status"] = "applied" if validation and validation["applied"] else "fallback"
        directory.mkdir(parents=True, exist_ok=True)
        # Save only accepted proposals. Evidence is diagnostic, not an authority
        # needed to replay an already validated plan against the same source.
        replay = dict(version=VERSION, fingerprint=identity, direction=report["direction"],
                      observations=observations,
                      treatments=[dict(asdict(treatments[i]), evidence=[]) for i in validation["applied"]])
        (directory / "plan.json").write_text(json.dumps(replay, indent=2), encoding="utf-8")
    except (PlanningUnavailable, ValueError, KeyError, TypeError, OSError) as exc:
        states, placements = baseline_states, baseline_placements
        report.update(status="fallback", error=str(exc))
        _finalize_diagnostics(report, plans, validation=validation)
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        report["requests"] = provider.events if provider else []
        try:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "diagnostics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        except OSError:
            report["diagnostics_write_failed"] = True
    return states, placements, report
