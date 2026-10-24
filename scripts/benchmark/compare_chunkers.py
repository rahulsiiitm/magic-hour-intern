#!/usr/bin/env python3
"""Side-by-side comparison of the greedy chunker vs the global phrase chunker.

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


def _run_greedy(words):
    from magic_hour_subtitles._2_speech.caption_chunker import chunk_words, refine_phrase_boundaries
    from magic_hour_subtitles.core.models import Word
    word_objs = [Word(text=w["text"], start=w["start"], end=w["end"]) for w in words]
    captions = chunk_words(word_objs, phrase_polish=True)
    captions = refine_phrase_boundaries(captions, portrait=False)
    return captions


def _run_phrase(words, diagnostics: bool = False):
    from magic_hour_subtitles._2_speech.phrase_chunker import phrase_chunk_words
    from magic_hour_subtitles.core.models import Word
    word_objs = [Word(text=w["text"], start=w["start"], end=w["end"]) for w in words]
    return phrase_chunk_words(word_objs, diagnostics=diagnostics)


def _phrase_text(caption) -> str:
    return " ".join(w.text for w in caption.words)


def _fmt_time(t: float) -> str:
    return f"{t:5.2f}s"


def _print_comparison(greedy, phrase_captions, phrase_diag=None) -> None:
    COL = 38
    DIVIDER = "-" * (COL * 2 + 7)

    print(f"\n{'GREEDY (chunk_words)':<{COL}}   {'PHRASE (phrase_chunk_words)':<{COL}}")
    print(DIVIDER)

    # Align by word position
    greedy_rows = [(
        _fmt_time(c.words[0].start),
        _phrase_text(c),
        len(c.words),
        c.words[-1].end - c.words[0].start,
    ) for c in greedy]
    phrase_rows = [(
        _fmt_time(c.words[0].start),
        _phrase_text(c),
        len(c.words),
        c.words[-1].end - c.words[0].start,
    ) for c in phrase_captions]

    max_rows = max(len(greedy_rows), len(phrase_rows))
    for i in range(max_rows):
        if i < len(greedy_rows):
            t, text, n, dur = greedy_rows[i]
            left = f"{t} {text[:COL - 9]:<{COL - 9}} ({n}w {dur:.1f}s)"
        else:
            left = ""
        if i < len(phrase_rows):
            t, text, n, dur = phrase_rows[i]
            right = f"{t} {text[:COL - 9]:<{COL - 9}} ({n}w {dur:.1f}s)"
        else:
            right = ""

        # Highlight rows that differ
        marker = " " if left.split("(")[0].strip() == right.split("(")[0].strip() else "!="
        print(f"{left:<{COL}}  {marker}  {right:<{COL}}")

    print(DIVIDER)
    print(f"Captions: greedy={len(greedy_rows)}  phrase={len(phrase_rows)}")


def _print_diagnostics(phrase_captions, diag_list) -> None:
    print("\n-- DIAGNOSTICS ------------------------------------------------")
    for i, (caption, d) in enumerate(zip(phrase_captions, diag_list)):
        print(f"\n[{i:2d}] {d.text!r}")
        print(f"     score={d.total_score:+.3f}  pause={d.pause_score:+.3f}  "
              f"ling={d.linguistic_score:+.3f}  width={d.width_score:+.3f}")
        if d.penalties:
            print(f"     penalties: {', '.join(d.penalties)}")
        if d.alternatives:
            alts = "  |  ".join(f"{t!r} ({s:+.2f})" for t, s in d.alternatives)
            print(f"     alternatives: {alts}")


def _print_summary(greedy, phrase_captions) -> None:
    # Identify phrases present in greedy but not in phrase (and vice versa)
    greedy_set = {_phrase_text(c) for c in greedy}
    phrase_set = {_phrase_text(c) for c in phrase_captions}
    removed = greedy_set - phrase_set
    added = phrase_set - greedy_set

    if removed or added:
        print("\n-- CHANGED PHRASES --------------------------------------------")
    if removed:
        for p in sorted(removed):
            print(f"  - {p!r}  (greedy, not in phrase)")
    if added:
        for p in sorted(added):
            print(f"  + {p!r}  (phrase, not in greedy)")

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
    print("\n-- KNOWN GREEDY PROBLEMS (still present in phrase?) ---------------")
    for phrase, reason in problem_phrases.items():
        phrase_still_has = any(_phrase_text(c) == phrase for c in phrase_captions)
        status = "[STILL IN phrase]" if phrase_still_has else "[FIXED]"
        print(f"  {status:<14} {phrase!r}  ({reason})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare greedy vs PHRASE (phrase_chunk_words) caption chunking."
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

    print("Running greedy chunker …")
    greedy = _run_greedy(words)

    print("Running PHRASE (phrase_chunk_words) chunker …")
    if args.diagnostics:
        phrase_result = _run_phrase(words, diagnostics=True)
        phrase_captions, phrase_diag = phrase_result
    else:
        phrase_captions = _run_phrase(words)
        phrase_diag = []

    _print_comparison(greedy, phrase_captions, phrase_diag)
    _print_summary(greedy, phrase_captions)
    if args.diagnostics and phrase_diag:
        _print_diagnostics(phrase_captions, phrase_diag)

    print()


if __name__ == "__main__":
    main()
