#!/usr/bin/env python3
"""Side-by-side comparison of legacy vs PHRASE_AWARE_CHUNKING_V2 caption sequences.

Does NOT run the full video pipeline — reads word timestamps from a saved
metadata JSON and runs both chunkers against those words.

Usage
-----
    python scripts/benchmark/compare_chunkers.py --video-id tom_holland_social_anxiety_01
    python scripts/benchmark/compare_chunkers.py --video-id tom_holland_social_anxiety_01 --diagnostics
    python scripts/benchmark/compare_chunkers.py --video-id tom_holland_social_anxiety_01 --style v3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running from repo root without installing the package
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

METADATA_DIR = ROOT / "benchmarks" / "metadata"
STYLES = ("v3",)   # only v3 metadata is saved currently


def _load_words(video_id: str, style: str) -> list[dict]:
    candidates = [
        METADATA_DIR / f"{video_id}_style_{style}.json",
        METADATA_DIR / f"{video_id}.json",
    ]
    for p in candidates:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            return data["words"]
    raise FileNotFoundError(
        f"No metadata found for {video_id!r} (tried {[str(c) for c in candidates]})"
    )


def _run_legacy(words):
    from magic_hour_subtitles._2_speech.caption_chunker import chunk_words, refine_phrase_boundaries
    from magic_hour_subtitles.core.models import Word
    word_objs = [Word(text=w["text"], start=w["start"], end=w["end"]) for w in words]
    captions = chunk_words(word_objs, phrase_polish=True)
    captions = refine_phrase_boundaries(captions, portrait=False)
    return captions


def _run_v2(words, diagnostics: bool = False):
    from magic_hour_subtitles._2_speech.caption_chunker_v2 import phrase_chunk_words
    from magic_hour_subtitles.core.models import Word
    word_objs = [Word(text=w["text"], start=w["start"], end=w["end"]) for w in words]
    return phrase_chunk_words(word_objs, diagnostics=diagnostics)


def _phrase_text(caption) -> str:
    return " ".join(w.text for w in caption.words)


def _fmt_time(t: float) -> str:
    return f"{t:5.2f}s"


def _print_comparison(legacy, v2_captions, v2_diag=None) -> None:
    COL = 38
    DIVIDER = "-" * (COL * 2 + 7)

    print(f"\n{'LEGACY (chunk_words)':<{COL}}   {'PHRASE_AWARE_V2':<{COL}}")
    print(DIVIDER)

    # Align by word position
    legacy_rows = [(
        _fmt_time(c.words[0].start),
        _phrase_text(c),
        len(c.words),
        c.words[-1].end - c.words[0].start,
    ) for c in legacy]
    v2_rows = [(
        _fmt_time(c.words[0].start),
        _phrase_text(c),
        len(c.words),
        c.words[-1].end - c.words[0].start,
    ) for c in v2_captions]

    max_rows = max(len(legacy_rows), len(v2_rows))
    for i in range(max_rows):
        if i < len(legacy_rows):
            t, text, n, dur = legacy_rows[i]
            left = f"{t} {text[:COL - 9]:<{COL - 9}} ({n}w {dur:.1f}s)"
        else:
            left = ""
        if i < len(v2_rows):
            t, text, n, dur = v2_rows[i]
            right = f"{t} {text[:COL - 9]:<{COL - 9}} ({n}w {dur:.1f}s)"
        else:
            right = ""

        # Highlight rows that differ
        marker = " " if left.split("(")[0].strip() == right.split("(")[0].strip() else "!="
        print(f"{left:<{COL}}  {marker}  {right:<{COL}}")

    print(DIVIDER)
    print(f"Captions: legacy={len(legacy_rows)}  v2={len(v2_rows)}")


def _print_diagnostics(v2_captions, diag_list) -> None:
    print("\n-- DIAGNOSTICS ------------------------------------------------")
    for i, (caption, d) in enumerate(zip(v2_captions, diag_list)):
        print(f"\n[{i:2d}] {d.text!r}")
        print(f"     score={d.total_score:+.3f}  pause={d.pause_score:+.3f}  "
              f"ling={d.linguistic_score:+.3f}  width={d.width_score:+.3f}")
        if d.penalties:
            print(f"     penalties: {', '.join(d.penalties)}")
        if d.alternatives:
            alts = "  |  ".join(f"{t!r} ({s:+.2f})" for t, s in d.alternatives)
            print(f"     alternatives: {alts}")


def _print_summary(legacy, v2_captions) -> None:
    # Identify phrases present in legacy but not in v2 (and vice versa)
    legacy_set = {_phrase_text(c) for c in legacy}
    v2_set = {_phrase_text(c) for c in v2_captions}
    removed = legacy_set - v2_set
    added = v2_set - legacy_set

    if removed or added:
        print("\n-- CHANGED PHRASES --------------------------------------------")
    if removed:
        for p in sorted(removed):
            print(f"  - {p!r}  (legacy, not in V2)")
    if added:
        for p in sorted(added):
            print(f"  + {p!r}  (V2, not in legacy)")

    # Highlight known problem phrases from the implementation plan
    problem_phrases = {
        "I'd say sort of": "ends on weak particle",
        "that we I can say": "starts mid-clause",
        "and I had was": "ends on auxiliary",
        "that because our dad's": "ends on possessive",
        "a comedian his job": "mixes two NPs",
        "from home she": "ends on pronoun",
        "was a photographer so to us": "gratuitous append",
        "didn't really work they": "ends on pronoun",
    }
    print("\n-- KNOWN LEGACY PROBLEMS (still present in V2?) ---------------")
    for phrase, reason in problem_phrases.items():
        v2_still_has = any(_phrase_text(c) == phrase for c in v2_captions)
        status = "[STILL IN V2]" if v2_still_has else "[FIXED]"
        print(f"  {status:<14} {phrase!r}  ({reason})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare legacy vs PHRASE_AWARE_V2 caption chunking."
    )
    parser.add_argument("--video-id", required=True,
                        help="Video ID matching a metadata JSON basename")
    parser.add_argument("--style", default="v3", choices=["v3"],
                        help="Style metadata to load (default: v3)")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Print per-caption score breakdown")
    args = parser.parse_args()

    print(f"Loading words for {args.video_id!r} (style={args.style}) …")
    words = _load_words(args.video_id, args.style)
    print(f"  {len(words)} words loaded.")

    print("Running legacy chunker …")
    legacy = _run_legacy(words)

    print("Running PHRASE_AWARE_V2 chunker …")
    if args.diagnostics:
        v2_result = _run_v2(words, diagnostics=True)
        v2_captions, v2_diag = v2_result
    else:
        v2_captions = _run_v2(words)
        v2_diag = []

    _print_comparison(legacy, v2_captions, v2_diag)
    _print_summary(legacy, v2_captions)
    if args.diagnostics and v2_diag:
        _print_diagnostics(v2_captions, v2_diag)

    print()


if __name__ == "__main__":
    main()
