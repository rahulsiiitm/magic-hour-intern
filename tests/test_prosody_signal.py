import ast
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from scripts.prosody_signal import ProsodyProfile, analyze_prosody, contour, motion_preview, smooth


class ProsodyTests(unittest.TestCase):
    def wave(self,frequency=180,gain=.1,seconds=3):
        t=np.arange(int(16000*seconds))/16000
        return gain*np.sin(2*np.pi*frequency*t)

    def captions(self):
        return [dict(start=i,end=i+1,text='one two three',word_count=3) for i in range(3)]

    def test_energy_gain_invariance(self):
        audio=np.concatenate([self.wave(gain=g,seconds=1) for g in (.05,.1,.2)])
        a=analyze_prosody(audio,self.captions()); b=analyze_prosody(audio*.4,self.captions())
        for x,y in zip(a['segments'],b['segments']):
            self.assertAlmostEqual(x['relative_energy'],y['relative_energy'],places=6)
        self.assertGreater(a['segments'][2]['relative_energy'],a['segments'][0]['relative_energy'])

    def test_pitch_relative_baseline(self):
        for frequency in (130,240):
            rows=analyze_prosody(self.wave(frequency),self.captions())['segments']
            self.assertAlmostEqual(rows[1]['relative_pitch'],0,places=5)

    def test_pitch_rise_and_fall(self):
        for direction in (1,-1):
            t=np.arange(16000)/16000
            f0=150 if direction==1 else 210
            audio=.1*np.sin(2*np.pi*(f0*t+direction*30*t*t))
            row=analyze_prosody(audio,[dict(start=0,end=1,word_count=3)])['segments'][0]
            self.assertGreater(direction*row['pitch_slope'],0)
            self.assertGreater(direction*row['pitch_rise'],0)

    def test_energy_rise_and_fall(self):
        t=np.arange(16000)/16000
        for direction in (1,-1):
            gain=np.linspace(.02,.2,len(t))[::direction]
            row=analyze_prosody(gain*np.sin(2*np.pi*180*t),[dict(start=0,end=1,word_count=3)])['segments'][0]
            self.assertGreater(direction*row['energy_slope'],0)

    def test_missing_pitch_and_silence(self):
        for audio in (np.zeros(16000),np.array([])):
            row=analyze_prosody(audio,[dict(start=0,end=1,word_count=3)])['segments'][0]
            self.assertIsNone(row['relative_pitch'])
            self.assertEqual(row['confidence'],0)
            self.assertEqual(row['raw_prosody_intensity'],.5)

    def test_context_rate_changes_and_pauses(self):
        captions=[dict(start=0,end=.34,word_count=3),dict(start=1,end=2,word_count=2),dict(start=2.5,end=3,word_count=4)]
        rows=analyze_prosody(self.wave(),captions)['segments']
        self.assertLess(rows[0]['contextual_rate'],rows[0]['local_rate'])
        self.assertAlmostEqual(rows[0]['pause_after'],.66)
        self.assertAlmostEqual(rows[1]['pause_before'],.66)
        self.assertNotEqual(rows[1]['rate_change'],0)

    def test_smoothing_peak_and_gap(self):
        rows=[dict(start=i,end=i+1,confidence=.8,value=v) for i,v in enumerate((.2,.9,.2))]
        result=smooth(rows,'value')
        self.assertEqual(result,smooth(rows,'value'))
        self.assertGreater(result[1],.7)
        self.assertLess(result[1],.9)
        rows[2].update(start=5,end=6)
        self.assertEqual(smooth(rows,'value')[2],.2)

    def test_intensity_and_motion_bounds(self):
        rows=analyze_prosody(self.wave(),self.captions())['segments']
        for row in rows:
            self.assertTrue(0<=row['raw_prosody_intensity']<=1)
            self.assertTrue(0<=row['smoothed_prosody_intensity']<=1)
        for sign in (-1,1):
            p=ProsodyProfile(relative_energy=sign,relative_rate=sign,energy_rise=sign,
                             pitch_rise=sign,pitch_confidence=1,confidence=1)
            values=motion_preview(p)['factors']
            self.assertTrue(all(.88<=v<=1.12 for v in values.values()))

    def test_baseline_identity_and_semantic_hero(self):
        preview=motion_preview(ProsodyProfile(confidence=.85),'INSANE')
        self.assertEqual(preview['base'],preview['hypothetical'])
        self.assertEqual(preview['semantic_hero'],'INSANE')
        low=motion_preview(ProsodyProfile(relative_energy=1,confidence=.1))
        self.assertEqual(low['base'],low['hypothetical'])

    def test_pitch_ablation_and_confidence(self):
        signal=ProsodyProfile(relative_energy=.3,pitch_rise=1,
                              pitch_confidence=1,confidence=.85)
        no_pitch=motion_preview(signal,'HERO',include_pitch=False)
        pitch=motion_preview(signal,'HERO',include_pitch=True)
        self.assertEqual(no_pitch['pitch_contribution']['hero_scale'],0)
        self.assertLessEqual(abs(pitch['pitch_contribution']['hero_scale']),.015)
        weak=motion_preview(replace(signal,pitch_confidence=.05),'HERO')
        self.assertLess(abs(weak['pitch_contribution']['hero_scale']),.001)

    def test_no_hero_has_no_hero_or_glow_modulation(self):
        preview=motion_preview(ProsodyProfile(relative_energy=1,pitch_rise=1,
                               pitch_confidence=1,confidence=.85),None)
        self.assertEqual(preview['factors']['hero_scale'],1)
        self.assertEqual(preview['factors']['glow'],1)

    def test_no_production_imports(self):
        root=Path(__file__).resolve().parents[1]
        tree=ast.parse((root/'scripts/prosody_signal.py').read_text())
        self.assertFalse(any(isinstance(n,ast.ImportFrom) and (n.module or '').startswith('magic_hour_subtitles') for n in ast.walk(tree)))
        for path in (root/'magic_hour_subtitles').glob('*.py'):
            self.assertNotIn('prosody_signal',path.read_text(encoding='utf-8'))

    def test_invalid_order(self):
        with self.assertRaises(ValueError):
            analyze_prosody(self.wave(),list(reversed(self.captions())))


if __name__=='__main__':
    unittest.main()
