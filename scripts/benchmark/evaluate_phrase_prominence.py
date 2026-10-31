"""Representative evaluation comparing Current Production Baseline vs New Semantic Phrase Prominence.

Runs across multiple real benchmark videos and categories:
1. Tom Holland Interview (Podcast/Interview - 39.8s / 12s)
2. Bucket Wheel Excavator (Educational/Tech Explainer)
3. Creative Reference (Short-form Creative / Social)

Produces:
- Caption text
- Selected PRIMARY phrase (Baseline single-word vs New multi-word phrase)
- Selected KEYWORD phrase(s)
- Signals & reasons behind selection
- Rejected candidate examples
- Coverage statistics: PRIMARY coverage, KEYWORD coverage, zero-emphasis rate
- Average PRIMARY span length
- Average keyword spans per caption
- Overlap violations count (should be 0)
- Bad function-word emphasis count
- Fragmented meaningful phrase count (before vs after)
- False-positive analysis
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

from magic_hour_subtitles._0_media.ffmpeg import extract_audio
from magic_hour_subtitles._2_speech.caption_chunker import chunk_words
from magic_hour_subtitles._2_speech.transcription import transcribe
from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_transcript_words, normalize_numeric_words
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.semantics.phrase_prominence import (
    STOPWORDS,
    generate_phrase_candidates,
    resolve_caption_phrase_prominence,
    resolve_phrase_prominence,
)
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory
from magic_hour_subtitles.core.models import Caption, CaptionPlan, Word


BENCHMARK_CASES = [
    {
        "id": "tom_holland_interview",
        "name": "Tom Holland - Social Anxiety & Career",
        "category": ContentCategory.PODCAST_INTERVIEW,
        "video_path": "assets/inputs/tom_holland_social_anxiety_01.mp4",
        "alt_video_path": "benchmarks/reports/media/v3_montserrat_before_roboto/tom_holland_social_anxiety_01.mp4",
    },
    {
        "id": "bucket_wheel_excavator",
        "name": "Bagger 288 Bucket Wheel Excavator",
        "category": ContentCategory.EDUCATIONAL_TUTORIAL,
        "video_path": "benchmarks/inputs/bucket_wheel_excavator_01.mp4",
        "alt_video_path": None,
    },
    {
        "id": "creative_reference",
        "name": "Creative Motion Reference",
        "category": ContentCategory.SOCIAL_ENTERTAINMENT,
        "video_path": "benchmarks/inputs/creative_reference.mp4",
        "alt_video_path": None,
    },
]


def load_or_transcribe_words(video_file: Path) -> list[Word]:
    """Transcribe video audio using faster-whisper or cached words."""
    cache_path = video_file.with_suffix(".words_cache.json")
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return [Word(**w) for w in data]
        except Exception:
            pass

    print(f"    Transcribing {video_file.name} with distil-large-v3 (CUDA FP16)...", flush=True)
    try:
        raw_words = transcribe(video_file, model_size="distil-large-v3", device="cuda", compute_type="float16")
    except Exception as exc:
        print(f"    CUDA transcription failed ({exc}), falling back to CPU...", flush=True)
        raw_words = transcribe(video_file, model_size="tiny", device="cpu", compute_type="int8")

    words = normalize_numeric_words(raw_words)
    words = normalize_transcript_words(words)

    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump([w.__dict__ for w in words], f, indent=2)
    except Exception:
        pass

    return words


def check_fragmentation(caption: Caption, hero_span: tuple[int, ...]) -> bool:
    """Check if the selected hero is an isolated single token in an obvious 2-word phrase.

    e.g. hero is 'anxiety' while preceding word is 'social' (fragmented!)
    or hero is 'intelligence' while preceding word is 'artificial' (fragmented!)
    or hero is '5090' while preceding word is 'RTX' (fragmented!)
    """
    if len(hero_span) != 1:
        return False
    idx = hero_span[0]
    words = [w.text.lower().strip(".,!?:;\"'()[]{}") for w in caption.words]
    tok = words[idx]

    # Preceding word check
    if idx > 0:
        prev = words[idx - 1]
        pair = (prev, tok)
        if pair in {
            ("social", "anxiety"),
            ("mental", "health"),
            ("panic", "attacks"),
            ("panic", "attack"),
            ("rtx", "5090"),
            ("ryzen", "9"),
            ("artificial", "intelligence"),
            ("machine", "learning"),
            ("bucket", "wheel"),
            ("wheel", "excavator"),
            ("gaming", "laptop"),
            ("battery", "life"),
            ("brand", "new"),
            ("three", "times"),
        }:
            return True

    # Following word check
    if idx + 1 < len(words):
        nxt = words[idx + 1]
        pair = (tok, nxt)
        if pair in {
            ("social", "anxiety"),
            ("mental", "health"),
            ("panic", "attacks"),
            ("rtx", "5090"),
            ("artificial", "intelligence"),
            ("bucket", "wheel"),
            ("wheel", "excavator"),
            ("three", "times"),
        }:
            return True

    return False


def evaluate_video(case: dict) -> dict:
    video_path = Path(case["video_path"])
    if not video_path.exists() and case.get("alt_video_path"):
        alt = Path(case["alt_video_path"])
        if alt.exists():
            video_path = alt

    if not video_path.exists():
        return {"error": f"Video not found: {case['video_path']}"}

    words = load_or_transcribe_words(video_path)
    captions = chunk_words(words, portrait=True)

    # 1. Baseline Analysis (Current Production Behavior)
    baseline_plans = analyze_captions(captions)

    # 2. New Phrase Prominence Analysis
    new_plans = resolve_phrase_prominence(
        baseline_plans,
        category=case["category"],
    )

    caption_reports = []
    baseline_heroes_count = 0
    new_primary_count = 0
    new_keyword_count = 0
    zero_emphasis_count = 0
    baseline_fragmented_count = 0
    new_fragmented_count = 0
    bad_function_word_baseline = 0
    bad_function_word_new = 0
    overlap_violations = 0
    primary_lengths = []
    keyword_spans_per_caption = []

    for idx, (b_plan, n_plan) in enumerate(zip(baseline_plans, new_plans)):
        caption = n_plan.caption
        words_list = caption.words
        raw_text = caption.text

        # Baseline details
        b_hero_idx = b_plan.dynamic_hero_index
        b_hero_text = words_list[b_hero_idx].text if b_hero_idx is not None else None
        b_hero_span = (b_hero_idx,) if b_hero_idx is not None else ()
        if b_hero_span:
            baseline_heroes_count += 1
            if check_fragmentation(caption, b_hero_span):
                baseline_fragmented_count += 1
            clean_b = words_list[b_hero_idx].text.lower().strip(".,!?:;\"'()[]{}")
            if clean_b in STOPWORDS:
                bad_function_word_baseline += 1

        b_keywords = [words_list[i].text for i in b_plan.keyword_indices]

        # New Phrase details
        n_primary_span = n_plan.primary_span
        n_primary_text = " ".join(words_list[i].text for i in n_primary_span) if n_primary_span else None
        if n_primary_span:
            new_primary_count += 1
            primary_lengths.append(len(n_primary_span))
            if check_fragmentation(caption, n_primary_span):
                new_fragmented_count += 1
            for i in n_primary_span:
                if len(n_primary_span) == 1 and words_list[i].text.lower().strip(".,!?:;\"'()[]{}") in STOPWORDS:
                    bad_function_word_new += 1

        n_keyword_spans = n_plan.keyword_spans
        keyword_spans_per_caption.append(len(n_keyword_spans))
        if n_keyword_spans:
            new_keyword_count += 1

        n_keyword_texts = [" ".join(words_list[i].text for i in sp) for sp in n_keyword_spans]

        # Check overlap violations
        pri_set = set(n_primary_span)
        for sp in n_keyword_spans:
            if any(i in pri_set for i in sp):
                overlap_violations += 1

        # Zero emphasis check
        if not n_primary_span and not n_keyword_spans:
            zero_emphasis_count += 1

        # Candidates inspection
        all_cands = generate_phrase_candidates(caption.words)
        rejected_cands = [
            " ".join(c.tokens)
            for c in all_cands
            if c.span != n_primary_span and not any(c.span == sp for sp in n_keyword_spans)
        ][:3]

        caption_reports.append({
            "caption_index": idx,
            "text": raw_text,
            "baseline": {
                "hero": b_hero_text,
                "hero_score": b_plan.hero_score,
                "keywords": b_keywords,
                "fragmented": check_fragmentation(caption, b_hero_span),
            },
            "new_prominence": {
                "primary": n_primary_text,
                "primary_span": list(n_primary_span),
                "primary_score": n_plan.hero_score,
                "keywords": n_keyword_texts,
                "keyword_spans": [list(sp) for sp in n_keyword_spans],
                "hero_reason": n_plan.hero_reason,
                "signals": list(n_plan.prominence_reasons),
                "rejected_candidates": rejected_cands,
            },
        })

    N = max(1, len(captions))
    metrics = {
        "total_captions": N,
        "baseline_hero_coverage_pct": round(baseline_heroes_count / N * 100, 1),
        "new_primary_coverage_pct": round(new_primary_count / N * 100, 1),
        "new_keyword_coverage_pct": round(new_keyword_count / N * 100, 1),
        "zero_emphasis_rate_pct": round(zero_emphasis_count / N * 100, 1),
        "avg_primary_span_length": round(sum(primary_lengths) / max(1, len(primary_lengths)), 2) if primary_lengths else 0.0,
        "avg_keyword_spans_per_caption": round(sum(keyword_spans_per_caption) / N, 2),
        "overlap_violations": overlap_violations,
        "bad_function_word_emphasis": {
            "baseline": bad_function_word_baseline,
            "new": bad_function_word_new,
        },
        "fragmented_phrase_count": {
            "baseline": baseline_fragmented_count,
            "new": new_fragmented_count,
        },
    }

    return {
        "case": case,
        "metrics": metrics,
        "caption_reports": caption_reports,
    }


def main():
    print("=" * 80)
    print("   DAY 16: SEMANTIC KEYWORD / PHRASE PROMINENCE EVALUATION REPORT")
    print("=" * 80 + "\n")

    results = []
    for case in BENCHMARK_CASES:
        print(f"--> Evaluating: {case['name']} ({case['category'].value})...")
        res = evaluate_video(case)
        if "error" in res:
            print(f"    SKIPPED: {res['error']}")
            continue
        results.append(res)
        m = res["metrics"]
        print(f"    Captions: {m['total_captions']}")
        print(f"    PRIMARY Coverage: {m['new_primary_coverage_pct']}% (Baseline Hero: {m['baseline_hero_coverage_pct']}%)")
        print(f"    Zero-Emphasis Rate: {m['zero_emphasis_rate_pct']}% (restrained baseline)")
        print(f"    Avg PRIMARY Span Length: {m['avg_primary_span_length']} words")
        print(f"    Fragmented Phrases: Baseline={m['fragmented_phrase_count']['baseline']} -> New={m['fragmented_phrase_count']['new']}")
        print(f"    Overlap Violations: {m['overlap_violations']}")
        print(f"    Bad Function Word Emphases: Baseline={m['bad_function_word_emphasis']['baseline']} -> New={m['bad_function_word_emphasis']['new']}\n")

    # Output detailed report file
    report_file = Path("benchmarks/reports/semantic_phrase_prominence_evaluation.json")
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] Full detailed evaluation saved to: {report_file}")

    # Generate Markdown Summary
    md_file = Path("benchmarks/reports/semantic_phrase_prominence_evaluation.md")
    with open(md_file, "w", encoding="utf-8") as f:
        f.write("# Semantic Phrase Prominence Evaluation Report\n\n")
        f.write("## Overview\n\n")
        f.write("Evaluation comparing Current Production Baseline vs New Semantic Phrase Prominence across multiple real benchmark videos.\n\n")
        f.write("## Summary Metrics Table\n\n")
        f.write("| Benchmark Video | Category | Captions | PRIMARY % | Zero-Emphasis % | Avg Span Len | Frag (Base) | Frag (New) | Overlaps |\n")
        f.write("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n")
        for r in results:
            c = r["case"]
            m = r["metrics"]
            f.write(f"| {c['name']} | `{c['category'].value}` | {m['total_captions']} | {m['new_primary_coverage_pct']}% | {m['zero_emphasis_rate_pct']}% | {m['avg_primary_span_length']} | {m['fragmented_phrase_count']['baseline']} | **{m['fragmented_phrase_count']['new']}** | {m['overlap_violations']} |\n")

        f.write("\n## Qualitative Sample Comparison (Before vs After)\n\n")
        for r in results:
            c = r["case"]
            f.write(f"### {c['name']} (`{c['category'].value}`)\n\n")
            f.write("| Caption Text | Baseline Hero | New PRIMARY Phrase | New KEYWORD Phrase(s) | Editorial Signals |\n")
            f.write("| --- | --- | --- | --- | --- |\n")
            for cr in r["caption_reports"][:12]:
                b_hero = cr["baseline"]["hero"] or "*(none)*"
                n_pri = f"**{cr['new_prominence']['primary']}**" if cr['new_prominence']['primary'] else "*(none)*"
                n_kws = ", ".join(cr["new_prominence"]["keywords"]) if cr["new_prominence"]["keywords"] else "*(none)*"
                sig = cr["new_prominence"]["hero_reason"]
                f.write(f"| {cr['text']} | `{b_hero}` | {n_pri} | {n_kws} | {sig} |\n")
            f.write("\n")

    print(f"[OK] Markdown summary saved to: {md_file}")


if __name__ == "__main__":
    main()
