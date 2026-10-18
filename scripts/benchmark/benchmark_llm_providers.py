"""Measure Gemini emphasis requests against production text-only prominence.

The five illustrative anchor lists are qualitative review references, not an
accuracy dataset. No GPU-memory or semantic-precision measurement is claimed.
Configure credentials in the environment before running this opt-in cloud tool.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magic_hour_subtitles._2_speech.prominence import analyze_word_prominence
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.creative_planning.provider import LocalJsonProvider, PlanningUnavailable
from magic_hour_subtitles.core.models import Caption, Word

BENCHMARK_PROMPTS = [
    {
        "id": "viral_hook",
        "caption": "I spent $50,000 to build the ultimate hidden gaming bunker.",
        "expected_anchors": ["$50,000", "ultimate", "hidden", "bunker"],
    },
    {
        "id": "podcast_insight",
        "caption": "When you look into deep space, you are literally looking back in time.",
        "expected_anchors": ["deep space", "literally", "time"],
    },
    {
        "id": "educational_fact",
        "caption": "The human brain consumes 20% of your total resting metabolic energy.",
        "expected_anchors": ["brain", "20%", "energy"],
    },
    {
        "id": "high_stakes_challenge",
        "caption": "If anyone touches this red button before midnight, they lose everything.",
        "expected_anchors": ["red button", "midnight", "lose everything"],
    },
    {
        "id": "emotional_storytelling",
        "caption": "My grandfather gave me this pocket watch right before he vanished.",
        "expected_anchors": ["grandfather", "pocket watch", "vanished"],
    },
]



def production_emphasis_indices(caption: str) -> list[int]:
    words = [Word(text, i * .3, (i + 1) * .3) for i, text in enumerate(caption.split())]
    plans = analyze_captions([Caption(words)])
    scores = analyze_word_prominence(np.array([], dtype=float), plans)[0]
    return [item.word_index for item in scores if item.selected]


def run_benchmark():
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print("ERROR: Configure GEMINI_API_KEY or GOOGLE_API_KEY in the environment.")
        return 1
    results = []
    with tempfile.TemporaryDirectory() as tmpdir:
        provider = LocalJsonProvider(tmpdir, model="gemini-3.5-flash", vision_model="", timeout=15)
        try:
            provider.check_availability()
        except PlanningUnavailable as exc:
            print(f"Provider unavailable: {exc}")
            return 1
        for item in BENCHMARK_PROMPTS:
            words = item["caption"].split()
            deterministic = production_emphasis_indices(item["caption"])
            started = time.perf_counter()
            error, selected, model = None, [], None
            try:
                result = provider.request("emphasis_benchmark",
                    'Select 1 to 3 word indices for emphasis. Return JSON: {"emphasis": [int]}.',
                    dict(caption=item["caption"], indexed_words=[f"{i}:{w}" for i, w in enumerate(words)]))
                selected = result.get("emphasis")
                if (not isinstance(selected, list) or not 1 <= len(selected) <= 3
                        or any(type(i) is not int or not 0 <= i < len(words) for i in selected)
                        or len(set(selected)) != len(selected)):
                    raise ValueError("Response must contain 1 to 3 distinct, in-range integer indices")
                if not provider.events or provider.events[-1].get("backend") != "gemini":
                    raise ValueError("Request did not record a successful Gemini response")
                model = provider.events[-1]["model"]
            except (PlanningUnavailable, ValueError, TypeError, AttributeError) as exc:
                error = str(exc)
                selected = []
            latency = (time.perf_counter() - started) * 1000
            results.append(dict(success=error is None, latency_ms=latency))
            print(f"[{item['id']}] production text-only: {[words[i] for i in deterministic]}")
            print(f"  Gemini ({model or 'unavailable'}, {latency:.1f} ms): "
                  f"{[words[i] for i in selected] if error is None else 'FAILED: ' + error}")
            print(f"  Qualitative anchor reference: {item['expected_anchors']}")
    successes = sum(r["success"] for r in results)
    print(f"Valid requests: {successes}/{len(results)}; failures: {len(results)-successes}")
    print(f"Mean request latency (including failures): {sum(r['latency_ms'] for r in results)/len(results):.1f} ms")
    print("Semantic accuracy and GPU memory were not measured.")
    return 0 if successes == len(results) else 1


if __name__ == "__main__":
    sys.exit(run_benchmark())
