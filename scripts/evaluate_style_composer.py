"""Four real-video comparisons reusing the motion evaluation media helpers."""
import json
from pathlib import Path
from magic_hour_subtitles.caption_analysis import analyze_captions
from magic_hour_subtitles.caption_composition import CaptionCompositionPolicy
from magic_hour_subtitles.creative_intent import resolve_creative_intent
from magic_hour_subtitles.creative_style import compose_style, video_style_identity
from magic_hour_subtitles.models import Caption
from magic_hour_subtitles.layout import LayoutEngine
from magic_hour_subtitles.compositor import compose
from scripts.evaluate_creative_motion import CASES, _extract_clip, _word, _style_and_layout, _audit, _review_strip
from scripts.evaluate_benchmarks import create_comparison_video


def evaluate():
    root = Path('outputs/style_composer_v1')
    rows = []
    for case in (CASES[0], CASES[2], CASES[3], CASES[4]):
        folder = root / case['id']
        video = _extract_clip(case, folder / 'source.mp4')
        words = [_word(case, w) for w in case['words']]
        plan = analyze_captions([Caption(words)], opening_word=words[0])[0]
        intent = resolve_creative_intent(plan, category=case['category'])
        base, layout = _style_and_layout(video, case['preset'])
        style, creative_layout, policy, metadata = compose_style(
            intent, plan, video_style_identity(case['category']), video, base, layout)
        audits = {}
        for name, s, l, p in [('MVP_inline', base, layout, CaptionCompositionPolicy()),
                              ('STYLE_COMPOSER_V1', style, creative_layout, policy)]:
            engine = LayoutEngine(video, s, l, p)
            states = engine.build_dynamic_states([plan])
            compose(folder/'source.mp4', folder/f'{name}.mp4', states, video, s)
            audits[name] = _audit(plan, engine, states, video, s, l)
        comparison = folder/'comparison.mp4'
        create_comparison_video(folder/'MVP_inline.mp4', folder/'STYLE_COMPOSER_V1.mp4',
            comparison, left_label='MVP_inline', right_label='STYLE_COMPOSER_V1')
        _review_strip(comparison, folder/'review.png',
            [words[0].start+.06, min(video.duration-.04, words[-1].start+.25)])
        rows.append(dict(case=case['id'], decision=metadata, audits=audits,
                         comparison=str(comparison.resolve())))
    (root/'evaluation.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(root/'evaluation.json')


if __name__ == '__main__':
    evaluate()
