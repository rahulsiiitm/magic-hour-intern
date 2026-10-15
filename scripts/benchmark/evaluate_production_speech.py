"""Comprehensive evaluation of the production Faster-Whisper speech pipeline.

Evaluates:
  1. distil-large-v3 FP16 raw transcription
  2. Numeric normalization (normalize_numeric_words)
  3. Acoustic CTC alignment (align_words via facebook/wav2vec2-base-960h)
  4. Acronym and token normalization (normalize_transcript_words)
  5. Caption chunking (chunk_words)

Against human-verified reference transcripts across 6 diverse video genres.
"""

from __future__ import annotations

import difflib
import argparse
import statistics
import json
import os
import re
import string
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from magic_hour_subtitles._2_speech.transcription import transcribe
from magic_hour_subtitles._2_speech.alignment import align_words
from magic_hour_subtitles._2_speech.caption_chunker import chunk_words
from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_numeric_words, normalize_transcript_words
from magic_hour_subtitles.core.models import Word


# ---------------------------------------------------------------------------
# Human-Verified Ground-Truth Dataset (6 Diverse Clips)
# ---------------------------------------------------------------------------
VERIFIED_BENCHMARK_SUITE = [
    {
        "video_id": "bucket_wheel_excavator_01",
        "video_path": str(PROJECT_ROOT / "benchmarks" / "inputs" / "bucket_wheel_excavator_01.mp4"),
        "category": "Technical Narration",
        "duration_s": 26.83,
        "key_challenges": "Numbers ('fourteen thousand tons', '365'), proper nouns ('Bagger 293'), heavy scale narrative",
        "reference_transcript": (
            "Turning this machine off is so insanely expensive that engineers literally leave it running forever. "
            "It weighs over fourteen thousand tons and is bigger than most buildings, but it moves so slowly that you could easily outwalk it. "
            "The crazy part is, even when there is no work to do, they never hit the off switch. "
            "Bringing this massive engine to a full stop and starting it back up burns through so much energy and money that it's actually cheaper to keep it running 365 days a year. "
            "That's why the Bagger 293, the largest land vehicle in the world, never sleeps."
        ),
    },
    {
        "video_id": "asus_product_tech",
        "video_path": str(PROJECT_ROOT / "assets" / "inputs" / "asus_product_tech.mp4"),
        "category": "Technical / Product Review",
        "duration_s": 37.60,
        "key_challenges": "Hardware proper nouns ('ASUS ROG Zephyrus Duo', 'Intel Panther Lake 386H', 'RTX 5090 GPU'), refresh rate ('120Hz')",
        "reference_transcript": (
            "This is the brand new ASUS ROG Zephyrus Duo. "
            "It's a 16-inch, double 16-inch display gaming laptop. "
            "It's a little on the heavy side, kind of like my first girlfriend, but you have everything here. "
            "You have the new Intel Panther Lake 386H processor paired with an RTX 5090 GPU. "
            "Tons of great ports to utilize on the sides of the laptop. "
            "A really cool external keyboard that can be moved everywhere else and 120Hz refresh rate on both of these displays. "
            "Now this is a very niche product and a very expensive product, but I'm going to be making a full video on it, so make sure to drop any questions you might have."
        ),
    },
    {
        "video_id": "tom_holland_social_anxiety_01",
        "video_path": str(PROJECT_ROOT / "assets" / "inputs" / "tom_holland_social_anxiety_01.mp4"),
        "category": "Conversational Talking Head",
        "duration_s": 39.77,
        "key_challenges": "Fast colloquial British English, conversational fillers ('like', 'sort of', 'kind of'), British spelling ('mum')",
        "reference_transcript": (
            "close to them. "
            "I'd say sort of more than a memory is just a feeling that we, I can say all of my brothers and I had, was that because our dad's a comedian, his job only ever existed once we had gone to bed. "
            "And our mum worked from home. She was a photographer. "
            "So to us as kids, our parents didn't really work. They just were always home. "
            "So we had this amazing foundation where no matter any time of the day, either mum or dad would be at the house. "
            "And we felt so kind of solid as a family, which is why like I kind of have this dream of one day having kids and putting my work to bed and just kind of being there as a dad."
        ),
    },
    {
        "video_id": "podcast_interview_01",
        "video_path": str(PROJECT_ROOT / "benchmarks" / "inputs" / "genre_expansion" / "podcast_interview_01.webm"),
        "category": "Podcast / Multi-Speaker Interview",
        "duration_s": 64.97,
        "key_challenges": "Two-speaker dialogue, room reverberation, legal EU terminology ('European Citizens' Initiative', 'de minimis', '0.01%')",
        "reference_transcript": (
            "Participatory democracy is a fairly new invention, started in February 2011 with the European Citizens' Initiative. "
            "And what the European Citizens' Initiative allows us to do in Europe is that seven citizens from seven member states can propose a law to the European Commission, "
            "and provided we raise at least a million signatures across at least seven member states with a de minimis of about 0.01% of the population of at least seven countries, "
            "then the European Commission have to consider passing that law. "
            "Wow. But that's a big task. That's seven countries and, well, I guess several million signatures if you've got to get to that percentage of the population. "
            "That's right. And what makes it really helpful for citizens is that the European Union allows us to collect signatures online and so we can run it as a"
        ),
    },
    {
        "video_id": "talking_head_explainer_01",
        "video_path": str(PROJECT_ROOT / "benchmarks" / "inputs" / "genre_expansion" / "talking_head_explainer_01.webm"),
        "category": "Scientific / Educational Explainer",
        "duration_s": 36.79,
        "key_challenges": "NASA astrophysics terminology, chemical element ('argon' vs 'our gun'), scientific instruments ('spectroscope')",
        "reference_transcript": (
            "If all of our astrophysical objects or anything that we're looking at were made up of one element, this would just be so easy, but we don't. "
            "So we have to do experiments on Earth like this to prove what we're looking at looks like what we are thinking we're looking at. "
            "So in here is argon. "
            "If we turn it on here, it glows as really pretty purple. "
            "And then if we look at it with a spectroscope, it shows us a very, specific fingerprint to argon."
        ),
    },
    {
        "video_id": "challenge_ice_bucket_01",
        "video_path": str(PROJECT_ROOT / "benchmarks" / "inputs" / "genre_expansion" / "challenge_ice_bucket_01.webm"),
        "category": "Noisy Ambient Audio / Fast Speech Stunt",
        "duration_s": 114.50,
        "key_challenges": "Outdoor echo, water splashing, celebrities ('Matt Damon', 'Ben Affleck', 'Jimmy Kimmel', 'George Clooney', 'Bono', 'Tom Brady'), acronyms ('ALS'), URLs ('Water.org')",
        "reference_transcript": (
            "Hi, this is Matt Damon. This is my ice bucket challenge. Ben Affleck and Jimmy Kimmel challenged me. "
            "So it took me a while to get back, so I got to pay the fine, which I will definitely do. "
            "It took me more than 24 hours, which was one of the rules. "
            "But it posed kind of a problem for me, not only because there's a drought here in California, but because I co-founded Water.org, "
            "and we envision the day when everybody has access to a clean drink of water, and there are about 800 million people in the world who don't. "
            "And so dumping a clean bucket of water on my head seemed a little crazy. "
            "So we also want to bring adequate sanitation to the 2.4 billion people on planet Earth who don't have it. "
            "So I thought a good thing to do to kind of tie those things together would be to take some toilet water. "
            "This is truly toilet water. I've been collecting it from various toilets around the house. "
            "And now, for those of you like my wife, who think this is really disgusting, keep in mind that the water in our toilets in the West is actually cleaner than the water that most people in the developing world have access to. "
            "So as disgusting as this may seem, hopefully it'll highlight the fact that this is a big problem and together we can do something about it. "
            "So I'm happy to take the challenge. Help knock out ALS, I'm all for that. "
            "For more information about the clean water crisis and sanitation crisis, please visit us at Water.org. "
            "Ben Affleck and Jimmy Kimmel, this is for you. Oh, yeah. That's a good one. God, please. Oh, I got it. Oh, yeah, yeah, yeah. "
            "George Clooney. George Clooney, my favorite actor. Bono, my favorite musician and Tom Brady, the greatest quarterback of all time. "
            "You guys are my three ice bucket challenges. Go get them and good luck."
        ),
    },
]


# ---------------------------------------------------------------------------
# Lexical Normalization & Levenshtein Alignment Utilities
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric words, stripping punctuation."""
    clean = re.sub(r"[^\w\s]", "", text.lower())
    return [w for w in clean.split() if w]


def compute_wer_details(ref_tokens: list[str], hyp_tokens: list[str]) -> dict[str, Any]:
    """Compute exact WER and classify substitutions, insertions, deletions."""
    matcher = difflib.SequenceMatcher(None, ref_tokens, hyp_tokens)
    substitutions: list[tuple[str, str]] = []
    insertions: list[str] = []
    deletions: list[str] = []
    hits = 0

    for tag, alo, ahi, blo, bhi in matcher.get_opcodes():
        if tag == "equal":
            hits += (ahi - alo)
        elif tag == "replace":
            ref_slice = ref_tokens[alo:ahi]
            hyp_slice = hyp_tokens[blo:bhi]
            min_len = min(len(ref_slice), len(hyp_slice))
            for i in range(min_len):
                substitutions.append((ref_slice[i], hyp_slice[i]))
            if len(ref_slice) > min_len:
                deletions.extend(ref_slice[min_len:])
            elif len(hyp_slice) > min_len:
                insertions.extend(hyp_slice[min_len:])
        elif tag == "delete":
            deletions.extend(ref_tokens[alo:ahi])
        elif tag == "insert":
            insertions.extend(hyp_tokens[blo:bhi])

    n_ref = len(ref_tokens)
    total_errors = len(substitutions) + len(deletions) + len(insertions)
    wer = total_errors / n_ref if n_ref > 0 else 0.0

    return {
        "n_ref": n_ref,
        "n_hyp": len(hyp_tokens),
        "hits": hits,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "total_errors": total_errors,
        "wer": wer,
    }


# ---------------------------------------------------------------------------
# Main Evaluation Runner
# ---------------------------------------------------------------------------
def run_evaluation() -> None:
    print("=" * 80)
    print("STARTING PRODUCTION SPEECH BASELINE VALIDATION")
    print("Engine: Faster-Whisper (distil-large-v3, FP16, beam_size=5, vad=True)")
    print("Downstream: CTC Alignment + Normalization + Caption Chunking")
    print("=" * 80)

    results: list[dict[str, Any]] = []

    for idx, item in enumerate(VERIFIED_BENCHMARK_SUITE, start=1):
        vid = item["video_id"]
        vpath = item["video_path"]
        ref_text = item["reference_transcript"]
        category = item["category"]
        dur = item["duration_s"]

        print(f"\n[{idx}/6] Evaluating: {vid} ({dur:.2f}s) - {category}")
        if not os.path.exists(vpath):
            print(f"  [ERROR] File not found: {vpath}")
            continue

        # 1. Step A: Raw Faster-Whisper
        t0 = time.perf_counter()
        raw_words = transcribe(vpath, language="en", speech_timing=False)
        t_raw = time.perf_counter() - t0
        raw_text = " ".join(w.text for w in raw_words)

        # 2. Step B: Production Numeric Normalization
        numeric_words = normalize_numeric_words(raw_words)

        # 3. Step C: Acoustic CTC Alignment
        t_align_start = time.perf_counter()
        try:
            aligned_words = align_words(vpath, numeric_words, language="en")
            align_ok = True
        except Exception as e:
            print(f"  [WARNING] align_words failed: {e}")
            aligned_words = numeric_words
            align_ok = False
        t_align = time.perf_counter() - t_align_start

        # 4. Step D: Production Acronym & Text Normalization
        normalized_words = normalize_transcript_words(aligned_words)
        normalized_text = " ".join(w.text for w in normalized_words)

        # 5. Step E: Caption Chunking
        caption_chunks = chunk_words(normalized_words, portrait=True)

        # Tokenization & WER Comparisons
        ref_tokens = tokenize(ref_text)
        raw_tokens = tokenize(raw_text)
        norm_tokens = tokenize(normalized_text)

        wer_raw = compute_wer_details(ref_tokens, raw_tokens)
        wer_norm = compute_wer_details(ref_tokens, norm_tokens)

        # Measure Timestamp Drift (Whisper native vs CTC aligned)
        drift_stats = []
        for rw, aw in zip(raw_words, aligned_words):
            if rw.text.strip().lower() == aw.text.strip().lower():
                drift_stats.append(abs(rw.start - aw.start))

        mean_drift = float(np.mean(drift_stats)) if drift_stats else 0.0
        max_drift = float(np.max(drift_stats)) if drift_stats else 0.0

        # Chunk quality metrics
        chunk_durations = [c.end - c.start for c in caption_chunks]
        chunk_word_counts = [len(c.words) for c in caption_chunks]

        print(f"  Raw Transcription: {t_raw:.2f}s ({dur/t_raw:.1f}x real-time), Words: {len(raw_words)}")
        print(f"  Raw WER: {wer_raw['wer']:.2%} (Subs: {len(wer_raw['substitutions'])}, Dels: {len(wer_raw['deletions'])}, Ins: {len(wer_raw['insertions'])})")
        print(f"  Normalized WER: {wer_norm['wer']:.2%} (Subs: {len(wer_norm['substitutions'])}, Dels: {len(wer_norm['deletions'])}, Ins: {len(wer_norm['insertions'])})")
        print(f"  CTC Alignment: {t_align:.2f}s, Mean Start Drift: {mean_drift*1000:.1f}ms, Max Drift: {max_drift*1000:.1f}ms")
        print(f"  Caption Chunks: {len(caption_chunks)}, Avg Dur: {np.mean(chunk_durations):.2f}s, Avg Words: {np.mean(chunk_word_counts):.1f}")

        # Record record
        results.append({
            "video_id": vid,
            "category": category,
            "duration_s": dur,
            "key_challenges": item["key_challenges"],
            "raw_faster_whisper": {
                "infer_time_s": t_raw,
                "throughput_x": dur / t_raw,
                "transcript": raw_text,
                "word_count": len(raw_words),
                "wer_details": {
                    "wer": wer_raw["wer"],
                    "total_errors": wer_raw["total_errors"],
                    "substitutions": wer_raw["substitutions"],
                    "deletions": wer_raw["deletions"],
                    "insertions": wer_raw["insertions"],
                },
            },
            "normalized_faster_whisper": {
                "transcript": normalized_text,
                "word_count": len(normalized_words),
                "wer_details": {
                    "wer": wer_norm["wer"],
                    "total_errors": wer_norm["total_errors"],
                    "substitutions": wer_norm["substitutions"],
                    "deletions": wer_norm["deletions"],
                    "insertions": wer_norm["insertions"],
                },
            },
            "reference_transcript": ref_text,
            "alignment": {
                "time_s": t_align,
                "mean_drift_ms": mean_drift * 1000,
                "max_drift_ms": max_drift * 1000,
            },
            "chunking": {
                "chunk_count": len(caption_chunks),
                "avg_duration_s": float(np.mean(chunk_durations)),
                "max_duration_s": float(np.max(chunk_durations)),
                "avg_words_per_chunk": float(np.mean(chunk_word_counts)),
                "max_words_per_chunk": int(np.max(chunk_word_counts)),
            },
        })

    # Save detailed JSON output
    out_dir = PROJECT_ROOT / "benchmarks" / "reports" / "asr_benchmark_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "production_speech_baseline_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[DONE] Evaluation complete! Results saved to: {out_path}")


def load_timed_words(path: Path) -> tuple[dict, list[dict]]:
    """Read reference words, exported word audits, or sealed CreativePlans."""
    data = json.loads(path.read_text(encoding="utf-8"))
    words = data.get("words")
    if words is None:
        words = []
        for caption in data.get("captions", data.get("segments", [])):
            if caption.get("words") and isinstance(caption["words"][0], str):
                words.extend(dict(word=w, start=s, end=e) for w, s, e in
                             zip(caption["words"], caption["word_starts"], caption["word_ends"]))
            else:
                words.extend(caption.get("words", []))
    return data, [dict(word=w.get("word", w.get("text", "")), start=float(w["start"]),
                       end=float(w.get("end", w["start"]))) for w in words]


def score_word_timings(reference: list[dict], hypothesis: list[dict]) -> dict:
    """Ordered lexical edit alignment with timing resolving repeated-word ties.

    Extra/missed words mean unmatched tokens against this reference, including
    recognition substitutions. A machine reference is not human ground truth.
    Report coverage as well as timing: dropping words cannot improve acceptance.
    """
    norm = lambda w: "".join(tokenize(w["word"]))
    n, m = len(reference), len(hypothesis)
    costs = [[(0, 0.) for _ in range(m + 1)] for _ in range(n + 1)]
    back = [[None for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        costs[i][0], back[i][0] = (i, 0.), "delete"
    for j in range(1, m + 1):
        costs[0][j], back[0][j] = (j, 0.), "insert"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            equal = norm(reference[i - 1]) == norm(hypothesis[j - 1])
            prev = costs[i - 1][j - 1]
            # A substitution is one unmatched word on each side. Maximizing
            # exact lexical matches avoids sacrificing the right repeated
            # occurrence just to substitute an unrelated trailing token.
            diagonal = (prev[0] + 2 * int(not equal), prev[1] +
                        (min(5., abs(hypothesis[j - 1]["start"] - reference[i - 1]["start"])) if equal else 0.))
            candidates = [(diagonal, "match" if equal else "substitute"),
                          ((costs[i - 1][j][0] + 1, costs[i - 1][j][1]), "delete"),
                          ((costs[i][j - 1][0] + 1, costs[i][j - 1][1]), "insert")]
            costs[i][j], back[i][j] = min(candidates, key=lambda c: c[0])
    matches, extra, missed, substitutions = [], [], [], []
    i, j = n, m
    while i or j:
        op = back[i][j]
        if op == "match":
            r, h = reference[i - 1], hypothesis[j - 1]
            matches.append(dict(word=r["word"], reference_start=r["start"],
                                hypothesis_start=h["start"], error_ms=1000 * (h["start"] - r["start"])))
        if op in ("delete", "substitute"):
            missed.append(reference[i - 1])
        if op in ("insert", "substitute"):
            extra.append(hypothesis[j - 1])
        if op == "substitute":
            substitutions.append((reference[i - 1]["word"], hypothesis[j - 1]["word"]))
        if op != "insert": i -= 1
        if op != "delete": j -= 1
    matches.reverse(); extra.reverse(); missed.reverse(); substitutions.reverse()
    errors = [row["error_ms"] for row in matches]
    within = sum(abs(e) <= 100 + 1e-6 for e in errors)
    return dict(reference_words=n, hypothesis_words=m, matched_words=len(matches),
        mean_error_ms=statistics.mean(errors) if errors else None,
        median_error_ms=statistics.median(errors) if errors else None,
        median_absolute_error_ms=statistics.median(map(abs, errors)) if errors else None,
        within_100ms=within, percent_within_100ms=100 * within / len(matches) if matches else 0.,
        percent_reference_within_100ms=100 * within / n if n else 0.,
        hallucinated_words=len(extra), missed_words=len(missed),
        extra_words=extra, missing_words=missed, substitutions=substitutions, matches=matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--end", type=float, default=float("inf"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.reference is None and args.plan is None:
        run_evaluation()
        return
    if not args.reference or not args.plan or not args.output:
        parser.error("Timing evaluation requires --reference, --plan and --output")
    ref_data, reference = load_timed_words(args.reference)
    plan_data, words = load_timed_words(args.plan)
    plan_hash = plan_data.get("source_sha256") or (plan_data.get("execution") or {}).get("source_sha256")
    if ref_data.get("source_sha256") and plan_hash != ref_data["source_sha256"]:
        parser.error("Plan and reference source SHA-256 differ")
    select = lambda ws: [w for w in ws if args.start <= w["start"] < args.end]
    report = score_word_timings(select(reference), select(words))
    report.update(reference=str(args.reference), plan=str(args.plan),
                  reference_model=ref_data.get("model"), interval=[args.start, None if np.isinf(args.end) else args.end])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in
                     ("matches", "extra_words", "missing_words", "substitutions")}, indent=2))


if __name__ == "__main__":
    main()
