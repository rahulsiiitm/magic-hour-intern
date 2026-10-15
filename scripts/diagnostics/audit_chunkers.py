"""Compare both chunkers on timed speech from saved canonical production plans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from magic_hour_subtitles._2_speech.caption_chunker import chunk_words
from magic_hour_subtitles._2_speech.chunking_rules import AVOID_END_WORDS, AVOID_START_WORDS
from magic_hour_subtitles._2_speech.caption_chunker_v2 import phrase_chunk_words
from magic_hour_subtitles._3_creative.creative_plan_io import load_creative_plan
from magic_hour_subtitles._3_creative.creative_plan_replay import reconstruct_caption_plans_from_creative_plan


# Readability bounds for comparing segmentations (common subtitle guidance);
# measurements for review, not runtime thresholds.
MAX_CHARS_PER_SECOND = 20.
MIN_DISPLAY_SECONDS = .8
MAX_DISPLAY_SECONDS = 5.


def _bare(token: str) -> str:
    return token.strip(".,!?;:\"'()[]…—-").lower()


def readability(captions) -> dict:
    """Objective segmentation quality, using production's own boundary rules."""
    n = len(captions) or 1
    durations = [max(c.end - c.start, 1e-6) for c in captions]
    texts = [' '.join(w.text for w in c.words) for c in captions]
    return dict(
        captions=len(captions),
        mean_words=round(sum(len(c.words) for c in captions) / n, 2),
        mean_seconds=round(sum(durations) / n, 2),
        too_fast=sum(len(t) / d > MAX_CHARS_PER_SECOND for t, d in zip(texts, durations)),
        too_brief=sum(d < MIN_DISPLAY_SECONDS for d in durations),
        too_long=sum(d > MAX_DISPLAY_SECONDS for d in durations),
        weak_end=sum(_bare(c.words[-1].text) in AVOID_END_WORDS for c in captions if c.words),
        weak_start=sum(_bare(c.words[0].text) in AVOID_START_WORDS for c in captions if c.words),
        single_word=sum(len(c.words) == 1 for c in captions),
    )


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
                greedy_readability=readability(greedy), phrase_readability=readability(phrase),
                greedy=before, phrase_aware=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plans', type=Path, required=True,
                        help='Canonical benchmark run, e.g. benchmarks/generated/<date>/canonical')
    parser.add_argument('--output', type=Path, help='Defaults to <plans>/chunker-audit.json')
    args = parser.parse_args()
    args.output = args.output or args.plans / 'chunker-audit.json'
    files = sorted(args.plans.glob('*_canonical.creative-plan.json'))
    if not files:
        parser.error('No canonical production plans found; run the production benchmark first.')
    rows = [audit(path) for path in files]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2)+'\n', encoding='utf-8')
    keys = ('too_fast', 'too_brief', 'too_long', 'weak_end', 'weak_start', 'single_word')
    print('plan | captions greedy/phrase | ' + ' | '.join(f'{k} g/p' for k in keys))
    for row in rows:
        g, p = row['greedy_readability'], row['phrase_readability']
        print(row['plan'].replace('_canonical.creative-plan.json', ''), '|', f"{g['captions']}/{p['captions']}", '|',
              ' | '.join(f"{g[k]}/{p[k]}" for k in keys))
    total = {name: {k: sum(r[f'{name}_readability'][k] for r in rows) for k in ('captions',) + keys}
             for name in ('greedy', 'phrase')}
    print('TOTAL', json.dumps(total))


if __name__ == '__main__':
    main()
