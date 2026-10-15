"""Compare both chunkers on timed speech from saved canonical production plans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from magic_hour_subtitles._2_speech.caption_chunker import chunk_words
from magic_hour_subtitles._2_speech.caption_chunker_v2 import phrase_chunk_words
from magic_hour_subtitles._3_creative.creative_plan_io import load_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import reconstruct_caption_plans_from_creative_plan


def audit(plan_path: Path) -> dict:
    plan = load_creative_plan(plan_path)
    plans = reconstruct_caption_plans_from_creative_plan(plan)
    words = [word for caption in plans for word in caption.caption.words]
    video = plan.execution_video_info
    if video is None:
        raise ValueError(f'{plan_path}: execution video metadata is required for chunker comparison')
    portrait = video.height > video.width
    greedy = chunk_words(words, portrait=portrait, phrase_polish=True)
    phrase = phrase_chunk_words(words, portrait=portrait)
    def segments(captions):
        return [dict(text=' '.join(word.text for word in caption.words),
                     start=caption.start, end=caption.end) for caption in captions]
    before, after = segments(greedy), segments(phrase)
    return dict(plan=plan_path.name, words=len(words), portrait=portrait,
                greedy_captions=len(greedy), phrase_captions=len(phrase),
                segmentation_identical=before == after,
                greedy=before, phrase_aware=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plans', type=Path, default=Path('outputs/canonical_benchmark'))
    parser.add_argument('--output', type=Path, default=Path('benchmarks/generated/chunker-audit.json'))
    args = parser.parse_args()
    files = sorted(args.plans.glob('*_canonical.creative-plan.json'))
    if not files:
        parser.error('No canonical production plans found; run the production benchmark first.')
    rows = [audit(path) for path in files]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2)+'\n', encoding='utf-8')
    for row in rows:
        print(row['plan'], row['greedy_captions'], row['phrase_captions'],
              'identical' if row['segmentation_identical'] else 'different segmentation')


if __name__ == '__main__':
    main()
