"""Deterministic acoustic fixtures for the evaluation-only analyzer."""
import ast
from dataclasses import asdict
from pathlib import Path
import unittest
import tempfile
import json
from unittest.mock import patch

import numpy as np
from scripts.audio_tone import (
    BaseStylePreview,
    analyze,
    contextual_speaking_rates,
    modulation_preview,
    pitch_hz,
    robust_baseline,
    smooth_arousal,
    stabilize_labels,
    tone_label,
)
from magic_hour_subtitles.models import StyleConfig


class AudioToneTests(unittest.TestCase):
    def test_sine_pitch_and_rms(self):
        audio = .2*np.sin(2*np.pi*200*np.arange(16000)/16000)
        self.assertAlmostEqual(pitch_hz(audio[:640],16000),200,delta=5)
        row = analyze(audio,[dict(start=0,end=1,text='one two',word_count=2)])['segments'][0]
        self.assertAlmostEqual(row['rms_energy'],.2/np.sqrt(2),places=4)
        self.assertAlmostEqual(row['pitch_mean'],200,delta=5)
        self.assertIsNone(row['tone_profile']['valence'])

    def test_silence_and_empty_audio_abstain(self):
        for audio in (np.zeros(16000),np.zeros(0)):
            row = analyze(audio,[dict(start=0,end=1,word_count=2)])['segments'][0]
            self.assertEqual(row['confidence'],0)
            self.assertEqual(row['tone_label'],'NEUTRAL')
            self.assertIsNone(row['pitch_mean'])
            self.assertEqual(row['rms_energy'],0)

    def test_short_segment_and_out_of_range_abstain(self):
        audio = np.ones(16000)*.1
        for start,end in ((0,.01),(3,4),(0,0)):
            row = analyze(audio,[dict(start=start,end=end,word_count=1)])['segments'][0]
            self.assertEqual(row['confidence'],0)
            self.assertIsNone(row['pitch_mean'])

    def test_noise_pitch_unavailable(self):
        noise = np.random.default_rng(42).normal(0,.1,640)
        self.assertIsNone(pitch_hz(noise,16000))

    def test_relative_normalization_is_gain_invariant(self):
        carrier = np.sin(2*np.pi*180*np.arange(16000)/16000)
        audio = np.concatenate([carrier*gain for gain in (.05,.1,.2,.1,.05)])
        segments = [dict(start=i,end=i+1,word_count=3) for i in range(5)]
        first, second = analyze(audio,segments), analyze(audio*.5,segments)
        for a,b in zip(first['segments'],second['segments']):
            self.assertAlmostEqual(a['arousal'],b['arousal'],places=5)
        self.assertGreater(first['segments'][2]['arousal'],first['segments'][0]['arousal'])
        repeated=analyze(audio,segments)
        self.assertEqual(first['baselines'],repeated['baselines'])
        self.assertEqual(first['segments'],repeated['segments'])

    def test_robust_baseline_and_labels(self):
        baseline = robust_baseline([1,1,1,1,100],.5)
        self.assertEqual(baseline['median'],1)
        self.assertEqual(baseline['scale'],.5)
        self.assertEqual(tone_label(.2,.2),'CALM')
        self.assertEqual(tone_label(.5,.5),'NEUTRAL')
        self.assertEqual(tone_label(.7,.6),'ENERGETIC')
        self.assertEqual(tone_label(.9,.9),'INTENSE')
        self.assertEqual(tone_label(.9,.9,False),'NEUTRAL')

    def test_pause_and_audio_offset(self):
        tone=.1*np.sin(2*np.pi*180*np.arange(6400)/16000)
        audio=np.concatenate([tone,np.zeros(3200),tone])
        row=analyze(audio,[dict(start=2,end=3,word_count=3)],audio_offset=2)['segments'][0]
        self.assertGreater(row['pause_ratio'],.1)
        self.assertEqual(row['pause_count'],1)
        self.assertAlmostEqual(row['speaking_rate'],3)

    def test_contextual_rate_stabilizes_short_caption(self):
        segments = [
            dict(start=0.0,end=1.0,word_count=3),
            dict(start=1.0,end=1.34,word_count=3),
            dict(start=1.34,end=2.5,word_count=3),
        ]
        rates = contextual_speaking_rates(segments, recording_bounds=(0,2.5))
        local = 3/.34
        self.assertGreater(local,8)
        self.assertLess(rates[1]['rate'],local)
        self.assertLess(rates[1]['rate'],4)

    def test_contextual_rate_at_recording_edges(self):
        segments=[dict(start=0,end=.5,word_count=2),dict(start=4.5,end=5,word_count=2)]
        first,last=contextual_speaking_rates(segments,recording_bounds=(0,5))
        self.assertAlmostEqual(first['span'],1.5)
        self.assertAlmostEqual(last['span'],1.5)
        self.assertLess(first['coverage'],1)
        self.assertLess(last['coverage'],1)

    def test_confidence_reduces_for_short_and_poor_pitch(self):
        carrier=.1*np.sin(2*np.pi*180*np.arange(32000)/16000)
        segments=[dict(start=0,end=.35,word_count=1),dict(start=.35,end=1.35,word_count=4)]
        rows=analyze(carrier,segments)['segments']
        self.assertLess(rows[0]['confidence'],rows[1]['confidence'])
        noise=np.random.default_rng(7).normal(0,.1,32000)
        noisy=analyze(noise,segments)['segments'][1]
        self.assertLess(noisy['confidence'],rows[1]['confidence'])

    def test_smoothing_is_deterministic_and_reduces_oscillation(self):
        rows=[]
        for index,arousal in enumerate((.58,.66,.57,.66,.58)):
            rows.append(dict(start=index,end=index+.5,raw_arousal=arousal,confidence=.8,
                             supported=True,intensity=.6))
        first=smooth_arousal(rows)
        self.assertEqual(first,smooth_arousal(rows))
        raw=[tone_label(v,.6) for v in (.58,.66,.57,.66,.58)]
        smoothed=stabilize_labels(rows,first)
        raw_flips=sum(a!=b for a,b in zip(raw,raw[1:]))
        smooth_flips=sum(a!=b for a,b in zip(smoothed,smoothed[1:]))
        self.assertLess(smooth_flips,raw_flips)

    def test_modulation_preview_bounds_and_neutral_identity(self):
        base=BaseStylePreview(entrance_duration_ms=200,hero_scale=1,glow_strength=1,emphasis_strength=1,font_family='fixed',placement_policy='fixed')
        neutral=modulation_preview('NEUTRAL',.8,base)
        self.assertFalse(neutral.applied)
        self.assertEqual(neutral.base,neutral.result)
        for label in ('CALM','ENERGETIC','INTENSE'):
            preview=modulation_preview(label,.8,base)
            self.assertTrue(preview.applied)
            self.assertGreaterEqual(preview.result['entrance_duration_ms'],170)
            self.assertLessEqual(preview.result['entrance_duration_ms'],230)
            self.assertEqual(preview.result['font_family'],'fixed')
            self.assertEqual(preview.result['placement_policy'],'fixed')

    def test_low_confidence_tone_does_not_modulate(self):
        preview=modulation_preview('INTENSE',.3)
        self.assertFalse(preview.applied)
        self.assertEqual(preview.base,preview.result)

    def test_no_production_dependency_or_config_mutation(self):
        before=asdict(StyleConfig())
        analyze(np.zeros(16000),[])
        self.assertEqual(before,asdict(StyleConfig()))
        root=Path(__file__).resolve().parents[1]/'magic_hour_subtitles'
        for path in root.glob('*.py'):
            tree=ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom):
                    self.assertNotIn('audio_tone',node.module or '')
                if isinstance(node,ast.Import):
                    self.assertTrue(all('audio_tone' not in a.name for a in node.names))

    def test_invalid_audio_and_bounds(self):
        with self.assertRaises(ValueError):
            analyze(np.array([np.nan]),[])
        with self.assertRaises(ValueError):
            analyze(np.zeros(16000),[dict(start=1,end=0)])

    def test_harness_decodes_once_and_reuses_saved_intervals(self):
        from scripts.evaluate_audio_tone import main
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            video=root/'video.mp4'
            metadata=root/'captions.json'
            captions=[dict(start=0,end=1,text='two words',word_count=2)]
            metadata.write_text(json.dumps(dict(input_video=str(video),captions=captions)))
            with patch('faster_whisper.audio.decode_audio',return_value=np.zeros(16000)) as decode, \
                 patch('magic_hour_subtitles.forced_alignment._audio_time_offset',return_value=0), \
                 patch('magic_hour_subtitles.transcriber._load_model') as model:
                main([str(video),'--metadata',str(metadata),'--output',str(root/'result.json')])
                decode.assert_called_once_with(str(video),sampling_rate=16000)
                model.assert_not_called()
            report=json.loads((root/'result.json').read_text())
            self.assertEqual(report['captions'],captions)
            self.assertTrue((root/'result.csv').is_file())


if __name__=='__main__':
    unittest.main()
