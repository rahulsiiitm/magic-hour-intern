import ast
from pathlib import Path
import unittest

from magic_hour_subtitles.models import FontRole, RenderedWord, SubtitleState
from scripts.prosody_signal import ProsodyProfile, motion_preview
from scripts.render_prosody_ab import resolve_variant


class ProsodyRenderABTests(unittest.TestCase):
    def signal(self, **changes):
        values=dict(relative_energy=0.,energy_rise=0.,relative_rate=0.,
                    pitch_rise=0.,pitch_confidence=0.,pause_strength=0.,confidence=.85)
        values.update(changes)
        return ProsodyProfile(**values)

    def test_baseline_and_zero_confidence_identity(self):
        for signal in (self.signal(),self.signal(relative_energy=1,confidence=0)):
            preview=motion_preview(signal,'hero',include_pitch=False)
            self.assertEqual(preview['base'],preview['factors'])

    def test_energy_has_bounded_hero_and_glow_response(self):
        low=motion_preview(self.signal(relative_energy=-1),'hero',include_pitch=False)['factors']
        high=motion_preview(self.signal(relative_energy=1),'hero',include_pitch=False)['factors']
        self.assertLess(low['hero_scale'],1); self.assertGreater(high['hero_scale'],1)
        self.assertLess(low['glow'],1); self.assertGreater(high['glow'],1)
        self.assertTrue(.94<=low['hero_scale']<=high['hero_scale']<=1.06)
        self.assertTrue(.90<=low['glow']<=high['glow']<=1.10)

    def test_rate_changes_entrance_and_reveal_within_bounds(self):
        slow=motion_preview(self.signal(relative_rate=-1),include_pitch=False)['factors']
        fast=motion_preview(self.signal(relative_rate=1),include_pitch=False)['factors']
        self.assertGreater(slow['entrance_duration'],1)
        self.assertLess(fast['entrance_duration'],1)
        self.assertGreater(slow['reveal_duration'],1)
        self.assertLess(fast['reveal_duration'],1)
        self.assertTrue(.90<=fast['entrance_duration']<=slow['entrance_duration']<=1.10)
        self.assertTrue(.92<=fast['reveal_duration']<=slow['reveal_duration']<=1.08)

    def test_energy_fall_and_pause_increase_settle(self):
        settled=motion_preview(self.signal(energy_rise=-1,pause_strength=1),include_pitch=False)
        self.assertGreater(settled['factors']['settle_fraction'],1)
        self.assertLessEqual(settled['factors']['settle_fraction'],1.10)

    def test_pitch_ablation_is_small_and_reliability_gated(self):
        signal=self.signal(pitch_rise=1,pitch_confidence=1)
        off=motion_preview(signal,'hero',include_pitch=False)
        on=motion_preview(signal,'hero',include_pitch=True)
        self.assertEqual(off['pitch_contribution']['hero_scale'],0)
        self.assertLessEqual(on['pitch_contribution']['hero_scale'],.015)
        poor=motion_preview(self.signal(pitch_rise=1,pitch_confidence=.02),'hero')
        self.assertLess(poor['pitch_contribution']['hero_scale'],.001)

    def test_no_semantic_hero_cannot_scale_or_glow(self):
        preview=motion_preview(self.signal(relative_energy=1,pitch_rise=1,
                               pitch_confidence=1),None)
        self.assertEqual(preview['factors']['hero_scale'],1)
        self.assertEqual(preview['factors']['glow'],1)

    def test_state_resolution_preserves_caption_bounds_and_layout(self):
        word=lambda opacity:RenderedWord('hero',100,200,is_current=True,
                         font_role=FontRole.HIGHLIGHT,scale=1.2,opacity=opacity,raw_start=0)
        states=[SubtitleState([word(.3)],0,.05,is_caption_entrance=True),
                SubtitleState([word(.7)],.05,.10,is_caption_entrance=True),
                SubtitleState([word(1)],.10,1)]
        signal=self.signal(relative_energy=1,relative_rate=1)
        row=dict(start=0,end=1,motion_preview_no_pitch=motion_preview(signal,'hero',include_pitch=False),
                 motion_preview_with_pitch=motion_preview(signal,'hero',include_pitch=True))
        resolved,_,_=resolve_variant(states,[row],pitch=False)
        self.assertEqual((resolved[0].start,resolved[-1].end),(0,1))
        self.assertEqual([(w.x,w.y) for s in resolved for w in s.rendered_words],
                         [(w.x,w.y) for s in states for w in s.rendered_words])
        self.assertEqual((states[0].start,states[1].end),(0,.10))
        self.assertGreater(resolved[0].rendered_words[0].scale,states[0].rendered_words[0].scale)

    def test_production_has_no_evaluation_import(self):
        root=Path(__file__).resolve().parents[1]
        for path in (root/'magic_hour_subtitles').glob('*.py'):
            tree=ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):
                    self.assertNotIn('prosody',node.module or '')
                elif isinstance(node,ast.Import):
                    self.assertTrue(all('prosody' not in item.name for item in node.names))


if __name__=='__main__': unittest.main()
