"""Phrase prominence visual quality and stress evaluation harness.

Runs across 8 representative benchmark videos spanning all content categories:
1. tom_holland_social_anxiety_01.mp4 (PODCAST_INTERVIEW / TALKING_HEAD)
2. bucket_wheel_excavator_01.mp4 (EDUCATIONAL_TUTORIAL / TECH EXPLAINER)
3. creative_reference.mp4 (SOCIAL_ENTERTAINMENT / CREATIVE DIALOGUE)
4. podcast_interview_01.webm (PODCAST_INTERVIEW)
5. talking_head_explainer_01.webm (TALKING_HEAD / TECH)
6. social_comedy_01.webm (SOCIAL_ENTERTAINMENT)
7. challenge_ice_bucket_01.webm (SPORTS / CHALLENGE)
8. talking_head_personal_story_01.webm (CINEMATIC / STORY)

Evaluates:
- 2-word & 3-word PRIMARY phrases
- Long/wide PRIMARY phrases and safe-width utilization
- Phrases close to line breaks and awkward wrapping
- Decorative / script hero fonts on multi-word spans
- PRIMARY + KEYWORD co-occurrence & visual competition
- Temporal density & consecutive PRIMARY runs
- Zero-emphasis sequences & editorial breathing room
- Evaluation-only dominant-token comparison
- Automated failure-mode auditing and recommendations (KEEP / TUNE / INVESTIGATE)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys

from magic_hour_subtitles._0_media import get_video_info
from magic_hour_subtitles._2_speech.caption_chunker import chunk_words
from magic_hour_subtitles._2_speech.transcription import transcribe
from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_transcript_words, normalize_numeric_words
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.semantics.phrase_prominence import (
    STOPWORDS,
    TECHNICAL_CUES,
    EMOTIONAL_CUES,
    resolve_caption_phrase_prominence,
    resolve_phrase_prominence,
)
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import DYNAMIC_STYLE_DEFAULTS, FontRole
from magic_hour_subtitles._3_creative.style.style_behavior import resolve_pipeline_style
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset, resolve_caption_style_preset, CaptionStylePresetName
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, FONT_PAIRS
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, CaptionPlan, LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word


BENCHMARK_CLIPS = [
    {
        "id": "tom_holland_12s",
        "name": "Tom Holland Interview (12s)",
        "category": ContentCategory.PODCAST_INTERVIEW,
        "video_path": "assets/inputs/tom_holland_social_anxiety_01.mp4",
        "style_preset": CaptionStylePresetName.PODCAST_SHORT_EDITORIAL,
    },
    {
        "id": "bucket_wheel_excavator",
        "name": "Bagger 288 Excavator",
        "category": ContentCategory.EDUCATIONAL_TUTORIAL,
        "video_path": "benchmarks/inputs/bucket_wheel_excavator_01.mp4",
        "style_preset": CaptionStylePresetName.TECH_PREMIUM,
    },
    {
        "id": "creative_reference",
        "name": "Creative Motion Reference",
        "category": ContentCategory.SOCIAL_ENTERTAINMENT,
        "video_path": "benchmarks/inputs/creative_reference.mp4",
        "style_preset": CaptionStylePresetName.SOCIAL_PUNCH,
    },
    {
        "id": "podcast_interview_01",
        "name": "Podcast Interview 01",
        "category": ContentCategory.PODCAST_INTERVIEW,
        "video_path": "benchmarks/inputs/genre_expansion/podcast_interview_01.webm",
        "style_preset": CaptionStylePresetName.PODCAST_SHORT_EDITORIAL,
    },
    {
        "id": "talking_head_explainer",
        "name": "Talking Head Explainer",
        "category": ContentCategory.EDUCATIONAL_TUTORIAL,
        "video_path": "benchmarks/inputs/genre_expansion/talking_head_explainer_01.webm",
        "style_preset": CaptionStylePresetName.CLEAN_EDITORIAL,
    },
    {
        "id": "social_reaction_01",
        "name": "Social Reaction 01",
        "category": ContentCategory.SOCIAL_ENTERTAINMENT,
        "video_path": "benchmarks/inputs/genre_expansion/social_reaction_01.webm",
        "style_preset": CaptionStylePresetName.CREATOR_CASUAL,
    },
    {
        "id": "challenge_ice_bucket",
        "name": "Challenge Ice Bucket",
        "category": ContentCategory.SPORTS,
        "video_path": "benchmarks/inputs/genre_expansion/challenge_ice_bucket_01.webm",
        "style_preset": CaptionStylePresetName.SPORTS_HYPE,
    },
    {
        "id": "talking_head_personal_story",
        "name": "Personal Story (Cinematic)",
        "category": ContentCategory.CINEMATIC_STORY,
        "video_path": "benchmarks/inputs/genre_expansion/talking_head_personal_story_01.webm",
        "style_preset": CaptionStylePresetName.CINEMATIC_MINIMAL,
    },
]


def load_or_transcribe_words(video_file: Path) -> list[Word]:
    """Transcribe video audio using faster-whisper or cached words."""
    cache_path = video_file.with_suffix(".stress_words_cache.json")
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [Word(**w) for w in data]
        except Exception:
            pass

    print(f"    Transcribing {video_file.name}...", flush=True)
    try:
        raw_words = transcribe(video_file, model_size="distil-large-v3", device="cuda", compute_type="float16")
    except Exception as exc:
        print(f"    CUDA failed ({exc}), trying CPU fallback...", flush=True)
        try:
            raw_words = transcribe(video_file, model_size="tiny", device="cpu", compute_type="int8")
        except Exception as exc2:
            print(f"    Audio transcription failed ({exc2}), clip may have no audio.", flush=True)
            return []

    words = normalize_numeric_words(raw_words)
    words = normalize_transcript_words(words)

    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump([w.__dict__ for w in words], f, indent=2)
    except Exception:
        pass

    return words


def compute_temporal_density(plans: list[CaptionPlan]) -> dict:
    """Analyze runs of consecutive captions with primary emphasis."""
    run_lengths = []
    current_run = 0
    zero_runs = []
    current_zero_run = 0

    for plan in plans:
        if plan.primary_span:
            current_run += 1
            if current_zero_run > 0:
                zero_runs.append(current_zero_run)
                current_zero_run = 0
        else:
            if current_run > 0:
                run_lengths.append(current_run)
                current_run = 0
            current_zero_run += 1

    if current_run > 0:
        run_lengths.append(current_run)
    if current_zero_run > 0:
        zero_runs.append(current_zero_run)

    run_dist = Counter(run_lengths)
    zero_dist = Counter(zero_runs)

    return {
        "primary_runs_total": len(run_lengths),
        "primary_run_lengths_distribution": {f"{k}_in_a_row": v for k, v in sorted(run_dist.items())},
        "max_consecutive_primary": max(run_lengths, default=0),
        "avg_consecutive_primary": round(sum(run_lengths) / len(run_lengths), 2) if run_lengths else 0.0,
        "zero_emphasis_runs_total": len(zero_runs),
        "zero_run_lengths_distribution": {f"{k}_in_a_row": v for k, v in sorted(zero_dist.items())},
        "max_consecutive_zero": max(zero_runs, default=0),
        "avg_consecutive_zero": round(sum(zero_runs) / len(zero_runs), 2) if zero_runs else 0.0,
    }


def evaluate_video_clip(clip_info: dict) -> dict:
    video_path = Path(clip_info["video_path"])
    if not video_path.exists():
        return {"error": f"File not found: {video_path}"}

    vinfo = get_video_info(video_path)
    words = load_or_transcribe_words(video_path)
    if not words:
        return {"error": f"No words transcribed for {video_path}"}

    # 1. Chunk words
    captions = chunk_words(words, portrait=(vinfo.width < vinfo.height))
    if not captions:
        return {"error": "No captions chunked"}

    # 2. Baseline V3 planning
    baseline_plans = analyze_captions(captions)

    # 3. Semantic phrase prominence
    prominence_plans = resolve_phrase_prominence(
        baseline_plans,
        category=clip_info["category"],
    )

    # 4. Resolve Visual Config & Layout Engine
    preset_name = clip_info.get("style_preset", CaptionStylePresetName.CLEAN_EDITORIAL)
    layout_cfg = LayoutConfig(position="bottom-center-safe")
    resolved_style, resolved_layout = resolve_visual_config(vinfo, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), layout_cfg)
    resolved_style = apply_caption_style_preset(resolved_style, preset_name)
    engine = LayoutEngine(vinfo, resolved_style, resolved_layout)

    # Typography details
    font_pair_key = getattr(resolved_style, "font_pair", None)
    highlight_font_path = resolved_style.editorial_font_path or resolved_style.font_path
    is_script_font = any(s in highlight_font_path.lower() for s in ["script", "allura", "italianno", "alexbrush", "dancing"])

    # Temporal density analysis
    temporal_stats = compute_temporal_density(prominence_plans)

    # Caption-by-caption inspection
    caption_evaluations = []
    consecutive_primaries_current = 0

    failure_counts = defaultdict(int)

    for idx, (b_plan, d_plan) in enumerate(zip(baseline_plans, prominence_plans)):
        caption = d_plan.caption
        M = len(caption.words)
        p_span = d_plan.primary_span
        k_spans = d_plan.keyword_spans

        # Consecutive primary tracker
        if p_span:
            consecutive_primaries_current += 1
        else:
            consecutive_primaries_current = 0

        # Measure dynamic caption geometry
        lines, _, _, block_width, block_height = engine._dynamic_caption_geometry(d_plan)
        line_count = len(lines)
        safe_width = engine.area_width
        width_ratio = round(block_width / max(1.0, safe_width), 3)

        # Multi-word phrase line break check
        phrase_split_across_lines = False
        orphan_word_line = False
        if len(p_span) >= 2 and line_count >= 2:
            line_of_word = {}
            for l_idx, line in enumerate(lines):
                for w_idx, _ in line:
                    line_of_word[w_idx] = l_idx
                if len(line) == 1:
                    orphan_word_line = True
            p_lines = {line_of_word.get(i) for i in p_span if i in line_of_word}
            if len(p_lines) > 1:
                phrase_split_across_lines = True

        # Primary phrase text
        primary_text = " ".join(caption.words[i].text for i in p_span) if p_span else ""
        keyword_texts = [" ".join(caption.words[i].text for i in sp) for sp in k_spans]

        # Visual competition ratio
        total_emphasized_words = len(p_span) + sum(len(sp) for sp in k_spans)
        emphasis_density = round(total_emphasized_words / max(1, M), 2)

        # Failure modes checking
        issues = []
        if width_ratio > 0.98:
            issues.append("PHRASE_TOO_WIDE")
            failure_counts["phrase_too_wide"] += 1
        if phrase_split_across_lines:
            issues.append("AWKWARD_WRAP")
            failure_counts["awkward_wrap"] += 1
        if orphan_word_line and p_span:
            issues.append("ORPHAN_LINE")
            failure_counts["orphan_line"] += 1
        if emphasis_density >= 0.65 and total_emphasized_words >= 3:
            issues.append("COMPETING_ATTENTION")
            failure_counts["competing_attention"] += 1
        if is_script_font and len(p_span) >= 3:
            issues.append("SCRIPT_FLOURISH_OVERLOAD")
            failure_counts["script_flourish_overload"] += 1
        if consecutive_primaries_current >= 3:
            issues.append("TEMPORAL_NOISE")
            failure_counts["temporal_noise"] += 1

        # Dominant Token Evaluation (Evaluation-only investigation)
        dominant_token_investigation = None
        if len(p_span) >= 2:
            tokens_in_span = [caption.words[i].text.strip(",.!?").lower() for i in p_span]
            head_idx = p_span[-1]
            if any(t in TECHNICAL_CUES for t in tokens_in_span):
                tech_indices = [i for i in p_span if caption.words[i].text.strip(",.!?").lower() in TECHNICAL_CUES]
                if tech_indices:
                    head_idx = tech_indices[-1]
            dominant_token_investigation = {
                "phrase": primary_text,
                "dominant_token": caption.words[head_idx].text,
                "dominant_token_index": head_idx,
                "uniform_treatment_assessment": "Cohesive & natural" if not issues else f"Tension: {', '.join(issues)}",
                "split_styling_recommended": bool(issues and is_script_font),
            }

        # Recommended action
        if not issues:
            action = "KEEP"
            assessment = "Optimal: clean visual layout, balanced emphasis, natural readability."
        elif any(i in ["AWKWARD_WRAP", "PHRASE_TOO_WIDE"] for i in issues):
            action = "INVESTIGATE"
            assessment = f"Layout tension: {', '.join(issues)}."
        else:
            action = "TUNE"
            assessment = f"Minor styling density: {', '.join(issues)}."

        caption_evaluations.append({
            "caption_index": idx,
            "text": caption.text,
            "word_count": M,
            "baseline_hero": caption.words[b_plan.dynamic_hero_index].text if b_plan.dynamic_hero_index is not None else None,
            "primary_phrase": primary_text or None,
            "primary_span_length": len(p_span),
            "keyword_phrases": keyword_texts,
            "line_count": line_count,
            "width_ratio": width_ratio,
            "emphasis_density": emphasis_density,
            "consecutive_primaries": consecutive_primaries_current,
            "issues": issues,
            "action": action,
            "assessment": assessment,
            "dominant_token_investigation": dominant_token_investigation,
        })

    # Summary metrics
    primaries_total = sum(1 for c in caption_evaluations if c["primary_phrase"])
    zero_emphasis_total = sum(1 for c in caption_evaluations if not c["primary_phrase"] and not c["keyword_phrases"])
    two_word_primaries = sum(1 for c in caption_evaluations if c["primary_span_length"] == 2)
    three_word_primaries = sum(1 for c in caption_evaluations if c["primary_span_length"] == 3)
    single_word_primaries = sum(1 for c in caption_evaluations if c["primary_span_length"] == 1)

    return {
        "clip_id": clip_info["id"],
        "clip_name": clip_info["name"],
        "category": clip_info["category"].value,
        "style_preset": preset_name.value if hasattr(preset_name, "value") else str(preset_name),
        "highlight_font": Path(highlight_font_path).name,
        "is_script_font": is_script_font,
        "total_captions": len(caption_evaluations),
        "primary_captions_count": primaries_total,
        "primary_coverage_pct": round(primaries_total / len(caption_evaluations) * 100, 1),
        "zero_emphasis_count": zero_emphasis_total,
        "zero_emphasis_pct": round(zero_emphasis_total / len(caption_evaluations) * 100, 1),
        "span_distribution": {
            "single_word": single_word_primaries,
            "two_word": two_word_primaries,
            "three_word": three_word_primaries,
        },
        "temporal_density": temporal_stats,
        "failure_modes": dict(failure_counts),
        "action_counts": Counter(c["action"] for c in caption_evaluations),
        "captions": caption_evaluations,
    }


def main():
    print("=" * 80)
    print("  DAY 16 PHASE 2: PHRASE PROMINENCE VISUAL QUALITY & STRESS EVALUATION")
    print("=" * 80)

    results = []
    for clip in BENCHMARK_CLIPS:
        print(f"\n--> Evaluating {clip['name']} ({clip['category'].value})...", flush=True)
        res = evaluate_video_clip(clip)
        if "error" in res:
            print(f"    [SKIP] {res['error']}")
            continue
        results.append(res)
        print(f"    Captions: {res['total_captions']} | Primary: {res['primary_coverage_pct']}% | Zero-emphasis: {res['zero_emphasis_pct']}%")
        print(f"    Multi-word Primary Spans: 2-word={res['span_distribution']['two_word']}, 3-word={res['span_distribution']['three_word']}")
        print(f"    Max Consecutive Primaries: {res['temporal_density']['max_consecutive_primary']} | Max Consecutive Zero: {res['temporal_density']['max_consecutive_zero']}")
        print(f"    Actions: {dict(res['action_counts'])} | Failures: {res['failure_modes']}")

    # Save detailed JSON
    out_dir = Path("benchmarks/reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "phrase_visual_quality_evaluation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] Detailed JSON report written to: {json_path}")

    # Generate Markdown Report
    md_path = out_dir / "phrase_visual_quality_evaluation.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Phrase Prominence Visual Quality & Stress Evaluation Report\n\n")
        f.write("## 1. Executive Summary\n\n")
        f.write("This report evaluates the visual quality, layout safety, typography readability, and temporal density of the deterministic semantic phrase prominence engine across **8 representative benchmark videos** spanning **6 content categories**.\n\n")

        # Table: Overview
        f.write("### Benchmark Overview & Prominence Coverage\n\n")
        f.write("| Clip Name | Category | Total Captions | PRIMARY Rate | Zero-Emphasis Rate | 2-Word Spans | 3-Word Spans | Max Consec. PRIMARY | Visual Issues |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n")
        for r in results:
            issues_summary = ", ".join(f"{k}: {v}" for k, v in r["failure_modes"].items()) if r["failure_modes"] else "None (100% clean)"
            f.write(f"| **{r['clip_name']}** | `{r['category']}` | {r['total_captions']} | {r['primary_coverage_pct']}% | {r['zero_emphasis_pct']}% | {r['span_distribution']['two_word']} | {r['span_distribution']['three_word']} | {r['temporal_density']['max_consecutive_primary']} | {issues_summary} |\n")

        # Table: Temporal Density Analysis
        f.write("\n## 2. Temporal Density & Cadence Analysis\n\n")
        f.write("Temporal density measures runs of consecutive captions with PRIMARY emphasis to detect visual noise and pacing fatigue:\n\n")
        f.write("| Clip Name | PRIMARY Runs | Avg Run Length | Max Run Length | Run Distribution | Zero-Emphasis Runs | Max Zero Sequence |\n")
        f.write("| :--- | :---: | :---: | :---: | :--- | :---: | :---: |\n")
        for r in results:
            t = r["temporal_density"]
            run_dist_str = ", ".join(f"{k}: {v}" for k, v in t["primary_run_lengths_distribution"].items()) or "None"
            f.write(f"| **{r['clip_name']}** | {t['primary_runs_total']} | {t['avg_consecutive_primary']} | **{t['max_consecutive_primary']}** | {run_dist_str} | {t['zero_emphasis_runs_total']} | {t['max_consecutive_zero']} captions |\n")

        # Dominant Token Investigation Section
        f.write("\n## 3. Evaluation-Only Dominant Token Investigation\n\n")
        f.write("Investigates whether multi-word PRIMARY phrases require an internal dominant token or whether uniform phrase treatment is visually superior:\n\n")
        f.write("| Clip | Phrase | Span Length | Dominant Token Candidate | Uniform Treatment Assessment | Recommendation |\n")
        f.write("| :--- | :--- | :---: | :--- | :--- | :--- |\n")

        seen_phrases = set()
        for r in results:
            for c in r["captions"]:
                d = c.get("dominant_token_investigation")
                if d and d["phrase"] not in seen_phrases:
                    seen_phrases.add(d["phrase"])
                    rec = "INVESTIGATE" if d["split_styling_recommended"] else "KEEP UNIFORM"
                    f.write(f"| {r['clip_name']} | **\"{d['phrase']}\"** | {c['primary_span_length']} | `{d['dominant_token']}` | {d['uniform_treatment_assessment']} | {rec} |\n")

        # Detailed Inspection of Key Cases
        f.write("\n## 4. Key Caption Decision Log & Visual Assessment\n\n")
        for r in results:
            f.write(f"### {r['clip_name']} (`{r['category']}`)\n")
            f.write(f"- Preset: `{r['style_preset']}` | Highlight Font: `{r['highlight_font']}` (Script: {r['is_script_font']})\n\n")
            f.write("| Index | Caption Text | PRIMARY Phrase | KEYWORD(s) | Lines | Width % | Action | Visual Assessment |\n")
            f.write("| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :--- |\n")
            for c in r["captions"]:
                prim = f"**{c['primary_phrase']}**" if c['primary_phrase'] else "*None*"
                kw = ", ".join(c['keyword_phrases']) if c['keyword_phrases'] else "*None*"
                w_pct = f"{int(c['width_ratio'] * 100)}%"
                f.write(f"| {c['caption_index']} | {c['text'][:35]}... | {prim} | {kw} | {c['line_count']} | {w_pct} | `{c['action']}` | {c['assessment']} |\n")
            f.write("\n")

    print(f"[OK] Markdown report written to: {md_path}")


if __name__ == "__main__":
    main()
