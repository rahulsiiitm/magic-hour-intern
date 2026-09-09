"""One continuous clean-speech evaluation; no production configuration changes."""
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from magic_hour_subtitles.caption_composition import CaptionCompositionPolicy
from magic_hour_subtitles.compositor import compose
from magic_hour_subtitles.creative_intent import resolve_creative_intent
from magic_hour_subtitles.creative_style import compose_style, video_style_identity
from magic_hour_subtitles.ffmpeg import get_video_info
from magic_hour_subtitles.layout import LayoutEngine
from magic_hour_subtitles.renderer import SubtitleRenderer
from scripts.evaluate_benchmarks import create_comparison_video
from scripts.evaluate_creative_motion import _audit, _style_and_layout
from scripts.evaluate_mvp_candidates import prepare


def evaluate():
    root = Path('outputs/style_sequence_v1')
    root.mkdir(parents=True, exist_ok=True)
    sample = dict(id='story_sequence',
        video='benchmarks/inputs/genre_expansion/talking_head_personal_story_01.webm',
        start=0, duration=26, category='cinematic-story', preset='cinematic-minimal')
    source, diagnostic, provenance = prepare(sample, root)
    video = get_video_info(source)
    plans = list(diagnostic.caption_plans)
    before = [asdict(p) for p in plans]
    base, layout = _style_and_layout(video, sample['preset'])
    identity = video_style_identity(sample['category'])
    baseline_states, creative_states, rows = [], [], []
    renderers = {}
    prev_animation = None
    anim_run = 0
    for i, plan in enumerate(plans):
        intent = resolve_creative_intent(plan, category=sample['category'],
                                        is_portrait=video.height > video.width)
        style, placement, policy, decision = compose_style(
            intent, plan, identity, video, base, layout,
            prev_animation=prev_animation, anim_run=anim_run)
        if not decision.get('fallback'):
            chosen = decision.get('animation')
            anim_run = anim_run + 1 if chosen == prev_animation else 1
            prev_animation = chosen
        audits = {}
        for name, s, l, p, target in (
            ('MVP_inline', base, layout, CaptionCompositionPolicy(), baseline_states),
            ('STYLE_COMPOSER_V1', style, placement, policy, creative_states)):
            engine = LayoutEngine(video, s, l, p)
            states = engine.build_dynamic_states([plan])
            audits[name] = _audit(plan, engine, states, video, s, l)
            target.extend(states)
        renderers[plan.caption.words[0].start] = SubtitleRenderer(video, style)
        rows.append(dict(index=i, text=plan.caption.text, start=plan.caption.start,
                         end=plan.caption.end, decision=decision, audits=audits))
    assert before == [asdict(p) for p in plans], 'Shared acoustic/planning data mutated'

    # The compositor owns timing and encoding; only PNG renderer dispatch varies.
    # Raw first-word timing survives its timeline normalization and gap insertion.
    class SequenceRenderer(SubtitleRenderer):
        def render_to_file(self, state, path):
            renderer = (renderers[state.rendered_words[0].raw_start]
                        if state.rendered_words else self)
            renderer.render(state).save(path)

    compose(source, root/'MVP_inline.mp4', baseline_states, video, base)
    with patch('magic_hour_subtitles.compositor.SubtitleRenderer', SequenceRenderer):
        compose(source, root/'STYLE_COMPOSER_V1.mp4', creative_states, video, base)
    create_comparison_video(root/'MVP_inline.mp4', root/'STYLE_COMPOSER_V1.mp4',
        root/'comparison.mp4', left_label='MVP_inline', right_label='STYLE_COMPOSER_V1')
    decisions = [r['decision'] for r in rows]
    animations = [d.get('animation', 'MVP_inline') for d in decisions]
    counts = {key: dict(Counter(d.get(key, 'MVP_inline') for d in decisions))
              for key in ('typography', 'palette', 'animation', 'speed', 'glow')}
    counts['intent'] = dict(Counter(d.get('intent', {}).get('mode', 'fallback') for d in decisions))
    counts['consecutive_animation_repeats'] = sum(a == b for a, b in zip(animations, animations[1:]))
    for key in ('typography', 'palette'):
        counts[key+'_switches'] = sum(a.get(key) != b.get(key) for a, b in zip(decisions, decisions[1:]))
    counts['centered_punch_captions'] = sum(d.get('placement') == 'center' for d in decisions)
    result = dict(source=sample, duration=video.duration, provenance=provenance,
                  acoustic_timings_unchanged=True, counts=counts, captions=rows)
    (root/'decisions.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    evaluate()
