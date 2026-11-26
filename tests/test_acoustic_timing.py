"""Speech-boundary regressions from the Tom Holland benchmark."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

try:
    import cv2
    import numpy as np
except ImportError:
    raise unittest.SkipTest("cv2 not installed")


from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._5_render.compositor import _compose_normal, compose
from magic_hour_subtitles._0_media.ffmpeg import run_ffmpeg
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, FontRole, LayoutConfig, PipelineConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._2_speech.prosody import audio_time_offset
from magic_hour_subtitles._2_speech.alignment import (_align_drift_guarded, _align_emissions, _alignment_text,
                                    _ctc_path, _refine_onsets_after_pauses, _decoder_onsets, _quiet_gap)
from magic_hour_subtitles.pipeline import run_pipeline
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import resolve_dynamic_style
from magic_hour_subtitles._2_speech.transcription import _transcribe_with_model, transcribe
from magic_hour_subtitles.core.contracts import CaptionStyleMode


class AcousticTimingTests(unittest.TestCase):
    def test_vocal_band_attack_is_detected_over_bass_without_using_global_shift(self):
        t = np.arange(16000) / 16000
        audio = .15 * np.sin(2 * np.pi * 100 * t)
        audio[6400:11200] += .15 * np.sin(2 * np.pi * 900 * t[6400:11200])
        words = [Word('voice', .55, .75, asr_start=.15, asr_end=.75)]
        corrected = _refine_onsets_after_pauses(words, audio, 0., speech_band=True)
        self.assertAlmostEqual(corrected[0].start, .4, delta=.015)
        self.assertEqual(corrected[0].asr_start, .15)
        self.assertEqual(corrected[0].end, .75)
        music = .15 * np.sin(2 * np.pi * 100 * t)
        self.assertEqual(_refine_onsets_after_pauses(words, music, 0., speech_band=True), words)

    def test_vocal_attack_skips_previous_word_echo_inside_the_pause(self):
        # "work ... they": a brief echo of the first word sits in near-silence
        # before the second word's real attack at 0.5 s.
        t = np.arange(16000) / 16000
        audio = 1e-4 * np.sin(2 * np.pi * 900 * t)
        audio[:2400] += .2 * np.sin(2 * np.pi * 900 * t[:2400])
        audio[4800:5600] += .01 * np.sin(2 * np.pi * 900 * t[4800:5600])
        audio[8000:12000] += .2 * np.sin(2 * np.pi * 900 * t[8000:12000])
        words = [Word('work', 0., .15), Word('they', .52, .75)]
        corrected = _refine_onsets_after_pauses(words, audio, 0., speech_band=True)
        self.assertAlmostEqual(corrected[1].start, .5, delta=.015)

    def test_pause_attack_refines_ctc_spike_without_changing_asr_or_end(self):
        audio = np.full(16000, 1e-4)
        audio[8000:12800] = .3 * np.sin(np.arange(4800) * 2 * np.pi * 220 / 16000)
        words = [Word('first', .2, .35), Word('attack', .67, .9, asr_start=.58,
                                            aligned_start=.67, aligned_end=.9)]
        refined = _refine_onsets_after_pauses(words, audio, .1)
        self.assertAlmostEqual(refined[1].start, .6, delta=.005)
        self.assertEqual(refined[1].aligned_start, refined[1].start)
        self.assertEqual(refined[1].asr_start, .58)
        self.assertEqual((refined[1].end, refined[1].aligned_end), (.9, .9))
        self.assertEqual(words[1].start, .67)

    def test_onset_refinement_preserves_connected_speech_music_and_search_limits(self):
        audio = np.full(16000, 1e-4)
        audio[8000:12800] = .3
        joined = [Word('first', .1, .55), Word('next', .57, .8)]
        self.assertEqual(_refine_onsets_after_pauses(joined, audio, 0.), joined)
        music = np.full(16000, .2)
        words = [Word('first', .1, .2), Word('next', .57, .8)]
        self.assertEqual(_refine_onsets_after_pauses(words, music, 0.), words)
        # A long continuous sound crossing the entire search window is not
        # evidence of a new word attack, even if an earlier pause was quiet.
        late = [Word('first', .1, .2), Word('next', .78, .9)]
        self.assertEqual(_refine_onsets_after_pauses(late, audio, 0.), late)
        self.assertEqual(_refine_onsets_after_pauses(words, np.zeros(10), 0.), words)
        outside = [Word('before', -.1, .1), Word('after', 2., 2.2)]
        self.assertEqual(_refine_onsets_after_pauses(outside, audio, 0.), outside)

    def test_redline_and_sara_encoded_words_appear_within_one_export_frame(self):
        from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
        from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template
        from magic_hour_subtitles._3_creative.style.template_adaptation import apply_template_execution_settings, adapt_template_plans
        from magic_hour_subtitles._5_render.compositor import overlay_frame_clock
        for template_id in ('redline_kinetic', 'sara'):
            for fps in (23.16, 24., 25., 25.9, 29.97, 30., 60.):
                with self.subTest(template=template_id, fps=fps), tempfile.TemporaryDirectory() as temp:
                    source, output = Path(temp)/'source.mp4', Path(temp)/'out.mp4'
                    run_ffmpeg('-v', 'error', '-y', '-f', 'lavfi', '-i',
                               f'color=black:s=320x180:r={fps}:d=1', '-c:v', 'libx264', str(source))
                    template = resolve_production_template(explicit_template=template_id).template
                    video = VideoInfo(320, 180, fps, 1.)
                    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, opening_fade_duration_ms=0), LayoutConfig())
                    style = apply_caption_style_preset(style, template.preset)
                    style, layout = apply_template_execution_settings(style, layout, template, video)
                    onset = .543
                    plans = adapt_template_plans(analyze_captions([Caption([Word('Voice', onset, .9,
                        aligned_start=onset, aligned_end=.9)])]), template, style=style, layout=layout, video_info=video)
                    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
                    states = engine.build_dynamic_states(plans)
                    compose(source, output, states, video, style, frame_exact_output=template.frame_exact_export,
                            exact_source_rate=template.frame_exact_export, causal_word_reveal=True)
                    capture = cv2.VideoCapture(str(output))
                    first_visible = None
                    output_fps = capture.get(cv2.CAP_PROP_FPS)
                    try:
                        index = 0
                        while True:
                            ok, frame = capture.read()
                            if not ok:
                                break
                            if np.count_nonzero(frame.max(axis=2) > 80) >= 10:
                                first_visible = index / output_fps
                                break
                            index += 1
                    finally:
                        capture.release()
                    self.assertIsNotNone(first_visible)
                    clock = overlay_frame_clock(video, style, frame_exact_output=template.frame_exact_export,
                                                exact_source_rate=template.frame_exact_export)
                    self.assertGreaterEqual(first_visible, onset - 1e-6)
                    self.assertLessEqual(first_visible-onset, float(1/clock)+.002)

    def test_numeric_alignment_keeps_display_text_and_acoustic_bounds(self):
        vocab = {'<pad>': 0, '|': 1, **{c: i + 2 for i, c in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}}
        cases = {'2026': 'two thousand twenty six', '50%': 'fifty percent',
                 '$100': 'one hundred dollars', '$1.50': 'one dollar fifty cents',
                 '-3.14': 'minus three point one four', '1,200.': 'one thousand two hundred',
                 '007': 'zero zero seven', '£0.01': 'zero pounds one penny',
                 # Model numbers: digits must be spoken or their audio falls outside the word.
                 '386H': 'three hundred eighty six H', '4K.': 'four K', 'RTX-5090': 'RTX five thousand ninety'}
        for text, spoken in cases.items():
            with self.subTest(text=text):
                self.assertEqual(_alignment_text(text), spoken)
                # Real CTC traversal over a known acoustic sequence, with blanks
                # between letters and silence before/after the numeric word.
                labels = [0] * 5
                for char in ('A|' + spoken.upper().replace(' ', '|') + '|B'):
                    labels.extend([vocab[char], 0])
                labels.extend([0] * 5)
                emissions = np.full((len(labels), len(vocab)), -20.)
                emissions[np.arange(len(labels)), labels] = 0
                words = [Word('a', 0, .1), Word(text, .1, .2), Word('b', .2, .3)]
                aligned = _align_emissions(words, emissions, np.arange(len(labels)) * .02, .02, vocab, 0)
                self.assertEqual([w.text for w in aligned], ['a', text, 'b'])
                self.assertAlmostEqual(aligned[1].start, .18)
                self.assertLess(aligned[1].end, aligned[2].start)
                self.assertEqual(aligned[1].asr_start, .1)
                self.assertEqual(aligned[1].alignment_source, 'wav2vec2-ctc')
                self.assertGreater(aligned[1].alignment_score, .99)

    def test_word_onsets_follow_letters_not_previous_speech_or_blank_frames(self):
        vocab = {'<pad>': 0, '|': 1, 'A': 2, 'B': 3}
        emissions = np.full((20, 4), -12.0)
        emissions[:, 0] = 0
        emissions[2:8, 0] = -12
        emissions[2:8, 2] = 0  # Previous word is still audible.
        emissions[8, 1] = 0
        emissions[13:16, 0] = -12
        emissions[13:16, 3] = 0
        words = [Word('a', 0, .08), Word('b', .08, .32)]
        aligned = _align_emissions(words, emissions, np.arange(20) * .02, .02, vocab, 0)
        self.assertAlmostEqual(aligned[1].start, .26)
        self.assertAlmostEqual(aligned[1].asr_start, .08)
        self.assertEqual(words[1].start, .08)
        self.assertEqual(aligned[1].alignment_source, 'wav2vec2-ctc')

    def test_drifted_alignment_is_reanchored_near_asr_time_under_music(self):
        vocab = {'<pad>': 0, '|': 1, 'A': 2, 'B': 3}
        emissions = np.full((150, 4), -12.0)
        emissions[:, 0] = 0
        emissions[2:4, 0], emissions[2:4, 2] = -12, 0      # "a" at its ASR time.
        emissions[52:54, 0], emissions[52:54, 3] = -1, -.9  # Weak "b" at its ASR time.
        emissions[140:142, 0], emissions[140:142, 3] = -12, 0  # Music lookalike 1.7 s later.
        words = [Word('a', 0, .1), Word('b', 1.0, 1.1)]
        times = np.arange(150) * .02
        whole = _align_emissions(words, emissions, times, .02, vocab, 0)
        self.assertAlmostEqual(whole[1].start, 2.8)
        guarded = _align_drift_guarded(words, emissions, times, .02, vocab, 0)
        self.assertAlmostEqual(guarded[0].start, whole[0].start)
        self.assertAlmostEqual(guarded[1].start, 1.04)
        self.assertEqual(guarded[1].alignment_source, 'wav2vec2-ctc')

    def test_reanchor_keeps_whole_clip_alignment_when_window_is_too_short(self):
        vocab = {'<pad>': 0, '|': 1, 'A': 2, 'B': 3}
        emissions = np.full((150, 4), -12.0)
        emissions[:, 0] = 0
        emissions[2:4, 0], emissions[2:4, 2] = -12, 0
        emissions[140:142, 0], emissions[140:142, 3] = -12, 0
        # ASR places "b" where no frames exist, so no local window can hold it.
        words = [Word('a', 0, .1), Word('b', 9.0, 9.1)]
        times = np.arange(150) * .02
        guarded = _align_drift_guarded(words, emissions, times, .02, vocab, 0)
        self.assertAlmostEqual(guarded[1].start, 2.8)

    def test_repeated_letters_require_a_separating_blank(self):
        scores = np.full((5, 3), -12.)
        scores[np.arange(5), [0, 2, 0, 2, 0]] = 0
        path = _ctc_path(scores, [2, 2], 0)
        self.assertEqual(path.tolist(), [0, 1, 2, 3, 4])

    def test_impossible_alignment_fails_instead_of_using_early_asr_timing(self):
        with self.assertRaises(ValueError):
            _ctc_path(np.zeros((2, 3)), [2, 2, 2], 0)

    def test_transcription_retains_raw_timing_for_the_separate_alignment_stage(self):
        model = Mock()
        model.transcribe.return_value = (iter([SimpleNamespace(words=[
            SimpleNamespace(word='only', start=12.28, end=12.76, probability=.9),
        ])]), object())
        # A silent opening: the opening-line recovery decodes nothing more.
        with patch('faster_whisper.audio.decode_audio', return_value=np.zeros(13 * 16000, np.float32)),              patch('faster_whisper.vad.get_speech_timestamps', return_value=[]):
            result = _transcribe_with_model(model, Path('audio.mp3'), 'en', None, speech_timing=True)
        self.assertEqual(result[0].start, 12.28)
        self.assertEqual(model.transcribe.call_count, 1)
        self.assertFalse(model.transcribe.call_args.kwargs['vad_filter'])
        self.assertEqual(model.transcribe.call_args.kwargs['temperature'], 0.)
        self.assertEqual(result[0].asr_start, 12.28)

    def test_letter_peaks_do_not_delay_onsets_or_change_repeated_occurrences(self):
        words = [Word('looks', 1.95, 2.25, asr_start=1.62, asr_end=2.24,
                      aligned_start=1.95, aligned_end=2.25, alignment_score=.8),
                 Word('Watch', 23.08, 23.4, asr_start=23.88, asr_end=24.3,
                      aligned_start=23.08, aligned_end=23.4, alignment_score=.4)]
        corrected = _decoder_onsets(words)
        self.assertEqual([w.start for w in corrected], [1.62, 23.88])
        self.assertEqual([w.aligned_start for w in corrected], [1.62, 23.88])
        self.assertEqual(corrected[1].end, 24.3)
        self.assertEqual(corrected[0].alignment_score, .8)
        shifted = _decoder_onsets(words, .043)
        self.assertAlmostEqual(shifted[1].start, 23.923)
        self.assertEqual(words[1].start, 23.08)

    def test_no_speech_gate_preserves_good_decode_under_music(self):
        from magic_hour_subtitles._2_speech.transcription import _segment_words
        token = SimpleNamespace(word='voice', start=1., end=1.3, probability=.95)
        segments = [SimpleNamespace(start=1., end=1.3, words=[token], no_speech_prob=.9, avg_logprob=-1.4),
                    SimpleNamespace(start=1., end=1.3, words=[token], no_speech_prob=.9, avg_logprob=-.3)]
        evidence = []
        words = _segment_words(segments, offset=30., evidence=evidence)
        self.assertEqual([(w.text, w.start) for w in words], [('voice', 31.)])
        self.assertEqual([s[-1] for s in evidence], [False, True])

    def test_split_percent_and_hyphen_tokens_rejoin_their_word(self):
        from magic_hour_subtitles._2_speech.transcription import _segment_words

        def decode(*tokens):
            words = [SimpleNamespace(word=text, start=start, end=end, probability=p)
                     for text, start, end, p in tokens]
            segment = SimpleNamespace(start=0., end=9., words=words, no_speech_prob=0., avg_logprob=-.2)
            return _segment_words([segment])

        joined = decode((' 26', 1., 1.4, .9), ('%.', 1.4, 1.6, .6), (' next', 2., 2.3, .8),
                        ('-gen', 2.3, 2.6, .9), (' three', 3., 3.2, .9), ('-stage', 3.2, 3.6, .9),
                        ('-ready,', 3.6, 3.9, .9), (' o', 4., 4.1, .9), ("'clock.", 4.1, 4.4, .9))
        self.assertEqual([w.text for w in joined], ['26%.', 'next-gen', 'three-stage-ready,', "o'clock."])
        elided = decode((' go', 1., 1.4, .9), (" 'cause", 1.4, 1.6, .9))
        self.assertEqual([w.text for w in elided], ['go', "'cause"])
        self.assertEqual((joined[0].start, joined[0].end, joined[0].asr_end, joined[0].aligned_end),
                         (1., 1.6, 1.6, 1.6))
        self.assertEqual(joined[0].confidence, .6)

        # A spaced dash, a later token, a sign after a word, a bare dash and
        # unspaced scripts stay as the decoder gave them.
        kept = decode((' Wait', 1., 1.3, .9), (' -No', 1.3, 1.5, .9), (' low', 2., 2.2, .9),
                      ('-speed', 2.6, 2.9, .9), (' rate', 3., 3.2, .9), ('%', 3.2, 3.3, .9),
                      (' and', 4., 4.2, .9), ('-', 4.2, 4.3, .9), (' 東', 5., 5.2, .9),
                      ('京', 5.2, 5.4, .9))
        self.assertEqual([w.text for w in kept],
                         ['Wait', '-No', 'low', '-speed', 'rate', 'and', '東', '京'])

    def test_cpu_fallback_keeps_speech_timing_enabled(self):
        with tempfile.TemporaryDirectory() as temp:
            audio = Path(temp) / 'audio.mp3'
            audio.write_bytes(b'audio')
            with patch('magic_hour_subtitles._2_speech.transcription._cuda_available', return_value=False), \
                 patch('magic_hour_subtitles._2_speech.transcription._load_model'), \
                 patch('magic_hour_subtitles._2_speech.transcription._transcribe_with_model') as run:
                with self.assertWarns(RuntimeWarning):
                    transcribe(audio, language='en', speech_timing=True)
                self.assertTrue(run.call_args.kwargs['speech_timing'])

    def test_crowded_caption_cannot_clamp_word_before_aligned_onset(self):
        video = VideoInfo(640, 360, 30, 3)
        style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
        engine = LayoutEngine(video, style, layout)
        words = [Word('a', 1, 1.1, aligned_start=1),
                 Word('pause', 1.1, 1.8, aligned_start=1.79)]
        states = engine.build_dynamic_states(analyze_captions([Caption(words)]))
        onset = min(s.start for s in states if any(w.text == 'pause' for w in s.rendered_words))
        self.assertGreaterEqual(onset, 1.79)

    def test_opening_fade_default_and_explicit_disable(self):
        video = VideoInfo(640, 360, 30, 3)
        self.assertEqual(resolve_dynamic_style(video, StyleConfig()).opening_fade_duration_ms, 600)
        self.assertEqual(resolve_dynamic_style(video, StyleConfig(opening_fade_duration_ms=0)).opening_fade_duration_ms, 0)

    def test_opening_word_is_capitalized_and_measured_as_a_highlight(self):
        words = [Word('close', .1, .4), Word('to', .45, .55), Word('them', .6, .8)]
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'in.mp4'
            source.write_bytes(b'video')
            config = PipelineConfig(source, Path(temp) / 'out.mp4', StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
            diagnostics = []
            with patch('magic_hour_subtitles.pipeline.transcribe', return_value=words), \
                 patch('magic_hour_subtitles.pipeline.align_words', return_value=words) as align, \
                 patch('magic_hour_subtitles.pipeline.VisionAnalyzer.analyze', return_value=[]), \
                 patch('magic_hour_subtitles.pipeline.compose') as render:
                run_pipeline(config, video_info=VideoInfo(640, 360, 30, 1),
                             diagnostics_callback=diagnostics.append)
            first = render.call_args.kwargs['states'][0].rendered_words[0]
            self.assertEqual(first.text, 'Close')
            self.assertEqual(first.font_role, FontRole.HIGHLIGHT)
            self.assertEqual(align.call_args.args[1][0].text, 'close')
            self.assertEqual(words[0].text, 'close')
            self.assertEqual(diagnostics[0].words[0].text, 'Close')
            self.assertEqual(diagnostics[0].speech_plan.words[0].text, 'close')
            self.assertEqual(
                [(word.start, word.end) for word in diagnostics[0].words],
                [(word.start, word.end) for word in diagnostics[0].speech_plan.words],
            )

        opening = analyze_captions([Caption(words)], opening_word=words[0])[0]
        later = analyze_captions([Caption([Word('close', 2, 2.3), Word('to', 2.4, 2.5), Word('them', 2.6, 2.8)])],
                                 opening_word=words[0])[0]
        self.assertEqual(opening.dynamic_hero_index, 0)
        self.assertIn(0, opening.keyword_indices)
        self.assertNotEqual(later.hero_reason, 'opening-word')

    def test_decoded_audio_is_mapped_back_to_its_delayed_video_timestamp(self):
        from faster_whisper.audio import decode_audio
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'delayed.mp4'
            run_ffmpeg('-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=black:s=64x64:r=30:d=1',
                       '-itsoffset', '0.2', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=0.7',
                       '-c:v', 'libx264', '-c:a', 'aac', str(source))
            samples = decode_audio(str(source), sampling_rate=16000)
            first_signal = np.flatnonzero(np.abs(samples) > .02)[0] / 16000
            self.assertAlmostEqual(first_signal + audio_time_offset(source), .2, delta=.01)

    def test_encoded_short_word_is_visible_and_never_precedes_its_acoustic_onset(self):
        # Sparse sources must gain animation frames before the text overlay.
        for fps in (4, 24, 30, 60):
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as temp:
                source, output = Path(temp) / 'source.mp4', Path(temp) / 'out.mp4'
                run_ffmpeg('-v', 'error', '-y', '-f', 'lavfi', '-i', f'color=black:s=320x180:r={fps}:d=1',
                           '-c:v', 'libx264', str(source))
                video = VideoInfo(320, 180, fps, 1)
                style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, opening_fade_duration_ms=0), LayoutConfig())
                engine = LayoutEngine(video, style, layout)
                onset = .543
                word = Word('I', onset, onset + .02, aligned_start=onset, aligned_end=onset + .02,
                            alignment_source='wav2vec2-ctc')
                states = engine.build_dynamic_states(analyze_captions([Caption([word])]))
                compose(source, output, states, video, style)
                capture = cv2.VideoCapture(str(output))
                output_fps = capture.get(cv2.CAP_PROP_FPS)
                self.assertAlmostEqual(output_fps, max(30, fps))
                visible = []
                try:
                    index = 0
                    while True:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        # Count the beginning of the fade, not only opaque text.
                        if frame.max() > 30:
                            visible.append(index / output_fps)
                        index += 1
                finally:
                    capture.release()
                self.assertTrue(visible)
                self.assertGreaterEqual(visible[0], onset)
                self.assertLessEqual(visible[0], onset + .03 + 1 / output_fps + .01)

    def test_encoded_opening_fades_picture_without_delaying_timeline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, overlay, output = [root / name for name in ('source.mp4', 'overlay.mkv', 'out.mp4')]
            run_ffmpeg('-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=white:s=64x64:r=30:d=1',
                       '-c:v', 'libx264', str(source))
            run_ffmpeg('-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=black@0:s=64x64:r=30:d=1,format=rgba',
                       '-c:v', 'png', str(overlay))
            _compose_normal(source, overlay, output, opening_fade_seconds=.6)
            capture = cv2.VideoCapture(str(output))
            try:
                brightness = []
                for index in (0, 9, 24):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, frame = capture.read()
                    self.assertTrue(ok)
                    brightness.append(float(frame.mean()))
                self.assertLess(brightness[0], 3)
                self.assertTrue(100 < brightness[1] < 150)
                self.assertGreater(brightness[2], 250)
                self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_COUNT), 30)
            finally:
                capture.release()



class StrandedLetterTests(unittest.TestCase):
    """A word's first letters aligned onto a stray sound well before the rest."""

    vocab = {'<pad>': 0, '|': 1, 'A': 2, 'B': 3, 'C': 4, 'D': 5, 'E': 6, 'F': 7}

    def align(self, letter_frames, level_by_second, word='abcdef', first_probability=.3):
        emissions = np.full((200, 8), -12.0)
        emissions[:, 0] = 0
        for position, (frame, letter) in enumerate(letter_frames):
            emissions[frame, 0], emissions[frame, self.vocab[letter]] = -12, 0
            if position == 0:  # the stray letter is weak evidence unless a test says otherwise
                emissions[frame, 0] = np.log(1 - first_probability) - 3
                emissions[frame, self.vocab[letter]] = np.log(first_probability)
        times = np.arange(200) * .02
        audio = np.concatenate([np.full(1600, 10 ** (db / 20)) for db in level_by_second])
        words = [Word(word, 0., 3.)]
        return _align_emissions(words, emissions, times, .02, self.vocab, 0, _quiet_gap(audio, 0.))[0]

    # 40 tenths of a second: a faint click at 0.5 s, speech from 2.0 s.
    quiet = [-40.] * 5 + [-22.] + [-40.] * 14 + [-18.] * 8 + [-40.] * 12
    rest = [(100 + 4 * i, letter) for i, letter in enumerate('BCDEF')]

    def test_a_stranded_first_letter_before_a_quiet_gap_moves_the_onset(self):
        word = self.align([(25, 'A'), *self.rest], self.quiet)
        self.assertAlmostEqual(word.start, 2.0)
        self.assertAlmostEqual(word.end, 2.34)
        self.assertEqual((word.text, word.asr_start, word.asr_end), ('abcdef', 0., 3.))

    def test_a_clearly_heard_first_letter_keeps_the_onset(self):
        word = self.align([(25, 'A'), *self.rest], self.quiet, first_probability=.95)
        self.assertAlmostEqual(word.start, .5)

    def test_sound_through_the_gap_keeps_the_onset(self):
        held = [-40.] * 5 + [-18.] * 23 + [-40.] * 12
        self.assertAlmostEqual(self.align([(25, 'A'), *self.rest], held).start, .5)

    def test_a_short_gap_or_a_large_prefix_keeps_the_onset(self):
        self.assertAlmostEqual(self.align([(85, 'A'), *self.rest], self.quiet).start, 1.7)
        half = [(25, 'A'), (27, 'B'), (29, 'C'), (100, 'D'), (104, 'E'), (108, 'F')]
        self.assertAlmostEqual(self.align(half, self.quiet).start, .5)

    def test_without_audio_evidence_the_forced_path_is_unchanged(self):
        emissions = np.full((200, 8), -12.0)
        emissions[:, 0] = 0
        for frame, letter in [(25, 'A'), *self.rest]:
            emissions[frame, 0], emissions[frame, self.vocab[letter]] = -12, 0
        word = _align_emissions([Word('abcdef', 0., 3.)], emissions, np.arange(200) * .02, .02, self.vocab, 0)[0]
        self.assertAlmostEqual(word.start, .5)

if __name__ == '__main__':
    unittest.main()


def test_short_word_cannot_absorb_a_measured_silent_pause():
    import magic_hour_subtitles._2_speech.alignment as alignment
    t = np.arange(19200) / 16000
    audio = np.zeros(len(t))
    audio[1600:4000] = .2 * np.sin(2*np.pi*900*t[1600:4000])
    audio[11200:16000] = .2 * np.sin(2*np.pi*900*t[11200:16000])
    words = [Word("hello", .15, .25, asr_start=.1, asr_end=.25, alignment_score=.99),
             Word("more", .8, .95, asr_start=.25, asr_end=.95, alignment_score=.99)]
    processor = SimpleNamespace(tokenizer=SimpleNamespace(get_vocab=lambda: {}))
    model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    with patch('faster_whisper.audio.decode_audio',return_value=audio), \
         patch.object(alignment,'_load_aligner',return_value=(processor,model)), \
         patch.object(alignment,'_emissions',return_value=(np.zeros((1,2)),np.array([0.]),.02)), \
         patch.object(alignment,'audio_time_offset',return_value=0.), \
         patch.object(alignment,'_align_drift_guarded',return_value=words):
        result = alignment.align_words('fixture.wav',words)
    assert abs(result[1].start - .7) <= .015
    assert result[1].asr_start == .25 and result[1].end == .95
    assert result[1].alignment_source == 'speech-band-attack/ctc-evidence'


def test_whisper_onset_cannot_lead_confident_ctc_evidence():
    import magic_hour_subtitles._2_speech.alignment as alignment
    audio = np.zeros(16000)
    # Connected speech: Whisper starts "I" 430 ms before its letter evidence.
    asr = [Word("But", .10, .50, asr_start=.10, asr_end=.50),
           Word("I", .50, .90, asr_start=.50, asr_end=.90)]
    ctc = [Word("But", .12, .45, asr_start=.10, asr_end=.50, alignment_score=.9),
           Word("I", .93, .98, asr_start=.50, asr_end=.90, alignment_score=.9)]
    processor = SimpleNamespace(tokenizer=SimpleNamespace(get_vocab=lambda: {}))
    model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    with patch('faster_whisper.audio.decode_audio', return_value=audio), \
         patch.object(alignment, '_load_aligner', return_value=(processor, model)), \
         patch.object(alignment, '_emissions', return_value=(np.zeros((1, 2)), np.array([0.]), .02)), \
         patch.object(alignment, 'audio_time_offset', return_value=0.), \
         patch.object(alignment, '_align_drift_guarded', return_value=ctc), \
         patch.object(alignment, '_refine_onsets_after_pauses', return_value=ctc):
        result = alignment.align_words('fixture.wav', asr)
    assert result[0].start == .10  # within the allowed lead: Whisper onset kept
    assert abs(result[1].start - .83) < 1e-9
    assert result[1].alignment_source == 'ctc-capped-whisper-onset'
    assert result[1].asr_start == .50


def test_low_confidence_opening_word_is_capped_when_attack_confirms_ctc():
    import magic_hour_subtitles._2_speech.alignment as alignment
    audio = np.zeros(64000)
    # Trailer opening over music: Whisper starts "It's" at 2.24 s, but the
    # letter peak and the measured vocal attack both sit at 2.63 s.
    asr = [Word("It's", 2.24, 2.80, asr_start=2.24, asr_end=2.80),
           Word("hero", 2.80, 3.16, asr_start=2.80, asr_end=3.16)]
    ctc = [Word("It's", 2.63, 2.75, asr_start=2.24, asr_end=2.80, alignment_score=.04),
           Word("hero", 2.85, 3.10, asr_start=2.80, asr_end=3.16, alignment_score=.9)]
    processor = SimpleNamespace(tokenizer=SimpleNamespace(get_vocab=lambda: {}))
    model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    with patch('faster_whisper.audio.decode_audio', return_value=audio),          patch.object(alignment, '_load_aligner', return_value=(processor, model)),          patch.object(alignment, '_emissions', return_value=(np.zeros((1, 2)), np.array([0.]), .02)),          patch.object(alignment, 'audio_time_offset', return_value=0.),          patch.object(alignment, '_align_drift_guarded', return_value=ctc),          patch.object(alignment, '_refine_onsets_after_pauses', return_value=ctc):
        result = alignment.align_words('fixture.wav', asr)
    assert abs(result[0].start - 2.53) < 1e-9
    assert result[0].alignment_source == 'ctc-capped-whisper-onset'


def test_weak_ctc_peak_cannot_pull_a_word_a_second_early_over_music():
    from dataclasses import replace
    import magic_hour_subtitles._2_speech.alignment as alignment
    audio = np.zeros(112000)
    # Whisper hears "We're" at 4.96 s; a 0.02-score letter peak and a music
    # attack sit at 4.0 s. The caption must not appear before the voice.
    asr = [Word("hero", 2.90, 3.16, asr_start=2.90, asr_end=3.16),
           Word("We're", 4.96, 5.52, asr_start=4.96, asr_end=5.52)]
    ctc = [Word("hero", 2.93, 3.10, asr_start=2.90, asr_end=3.16, alignment_score=.9),
           Word("We're", 4.01, 4.10, asr_start=4.96, asr_end=5.52, alignment_score=.02)]
    attacks = [ctc[0], replace(ctc[1], start=4.0, aligned_start=4.0)]
    processor = SimpleNamespace(tokenizer=SimpleNamespace(get_vocab=lambda: {}))
    model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    with patch('faster_whisper.audio.decode_audio', return_value=audio),          patch.object(alignment, '_load_aligner', return_value=(processor, model)),          patch.object(alignment, '_emissions', return_value=(np.zeros((1, 2)), np.array([0.]), .02)),          patch.object(alignment, 'audio_time_offset', return_value=0.),          patch.object(alignment, '_align_drift_guarded', return_value=ctc),          patch.object(alignment, '_refine_onsets_after_pauses', return_value=attacks):
        result = alignment.align_words('fixture.wav', asr)
    assert result[1].start == 4.96


@pytest.mark.parametrize("attack_start, shown", [(1.98, 2.60), (2.40, 2.40)])
def test_long_pause_attack_cannot_show_a_word_well_before_the_decoder_heard_it(attack_start, shown):
    import magic_hour_subtitles._2_speech.alignment as alignment
    audio = np.zeros(64000)
    # "Can" after a pause: a peak on an earlier sound is not this word's onset.
    asr = [Word("yeah", .50, .80, asr_start=.50, asr_end=.80),
           Word("Can", 2.60, 3.10, asr_start=2.60, asr_end=3.10)]
    ctc = [Word("yeah", .52, .78, asr_start=.50, asr_end=.80, alignment_score=.9),
           Word("Can", attack_start + .05, 3.05, asr_start=2.60, asr_end=3.10, alignment_score=.23)]
    attacks = [ctc[0], replace(ctc[1], start=attack_start)]
    processor = SimpleNamespace(tokenizer=SimpleNamespace(get_vocab=lambda: {}))
    model = SimpleNamespace(config=SimpleNamespace(pad_token_id=0))
    with patch('faster_whisper.audio.decode_audio', return_value=audio), \
         patch.object(alignment, '_load_aligner', return_value=(processor, model)), \
         patch.object(alignment, '_emissions', return_value=(np.zeros((1, 2)), np.array([0.]), .02)), \
         patch.object(alignment, 'audio_time_offset', return_value=0.), \
         patch.object(alignment, '_align_drift_guarded', return_value=ctc), \
         patch.object(alignment, '_refine_onsets_after_pauses', return_value=attacks):
        result = alignment.align_words('fixture.wav', asr)
    assert abs(result[1].start - shown) < 1e-9
