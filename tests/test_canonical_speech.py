from __future__ import annotations

import hashlib
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from magic_hour_subtitles._2_speech.canonical_speech import (
    NORMALIZATION_STAGES,
    SPEECH_PLAN_SCHEMA_VERSION,
    CanonicalSpeechPlan,
    CanonicalWord,
    SpeechProvenance,
    build_canonical_speech_plan,
    separate_stacked_onsets,
    _uncertain_windows,
    _unsupported_word_indices,
    _merge_recovery_words,
)
from magic_hour_subtitles._2_speech.transcription import (
    PROMPT_CHAR_LIMIT,
    TranscriptionResult,
    _resolve_language,
    prompt_fingerprint,
    transcribe_with_provenance,
)
from magic_hour_subtitles.core.models import Word


def _word(text="hello", start=0.1, end=0.4, **overrides):
    values = {
        "text": text,
        "start": start,
        "end": end,
        "confidence": 0.91,
        "asr_start": start - 0.01,
        "asr_end": end + 0.01,
        "aligned_start": start,
        "aligned_end": end,
        "alignment_score": 0.82,
        "alignment_source": "wav2vec2-ctc",
    }
    values.update(overrides)
    return Word(**values)


def _provenance(**overrides):
    values = {
        "asr_engine": "faster-whisper",
        "asr_package_version": "1.0",
        "requested_model": "distil-large-v3",
        "requested_device": "cuda",
        "requested_compute_type": "float16",
        "fallback_model": "small.en",
        "effective_model": "distil-large-v3",
        "effective_device": "cuda",
        "effective_compute_type": "float16",
        "language": "en",
        "speech_timing": True,
        "prompt_fingerprint": None,
        "script_correction_applied": False,
        "script_content_hash": None,
        "alignment_applied": True,
        "alignment_model": "alignment-model",
        "alignment_revision": "revision",
        "alignment_language": "en",
        "alignment_state": "applied",
        "normalization_stages": NORMALIZATION_STAGES,
    }
    values.update(overrides)
    return SpeechProvenance(**values)


def _build(tmp_path, words, **overrides):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    options = {
        "language": "en",
        "prompt": None,
        "model_size": "distil-large-v3",
        "device": "cuda",
        "compute_type": "float16",
        "cpu_model_size": "small.en",
        "speech_timing": False,
        "transcribe_fn": Mock(return_value=list(words)),
    }
    options.update(overrides)
    return build_canonical_speech_plan(audio, audio, **options)


def test_contract_is_frozen_tuple_backed_and_sequential(tmp_path):
    plan = _build(tmp_path, [_word("one"), _word("two", 0.5, 0.8)])

    assert plan.schema_version == SPEECH_PLAN_SCHEMA_VERSION
    assert isinstance(plan.words, tuple)
    assert tuple(word.index for word in plan.words) == (0, 1)
    with pytest.raises(FrozenInstanceError):
        plan.language = "fr"
    with pytest.raises(FrozenInstanceError):
        plan.words[0].text = "changed"
    with pytest.raises(FrozenInstanceError):
        plan.provenance.language = "fr"


def test_canonical_word_legacy_round_trip_is_exact_and_fresh():
    original = _word()
    canonical = CanonicalWord.from_legacy(0, original)

    first = canonical.to_legacy()
    second = canonical.to_legacy()

    assert first == original
    assert first is not original
    assert second is not first
    first.text = "mutable"
    assert canonical.text == "hello"
    assert second.text == "hello"


def test_plan_rejects_nonsequential_word_identity():
    with pytest.raises(ValueError, match="sequential"):
        CanonicalSpeechPlan(
            SPEECH_PLAN_SCHEMA_VERSION,
            "en",
            (CanonicalWord.from_legacy(2, _word()),),
            _provenance(),
        )


def test_builder_preserves_exact_stage_order(tmp_path):
    audio = tmp_path / "audio.mp3"
    script = tmp_path / "script.txt"
    audio.write_bytes(b"audio")
    script.write_text("hello", encoding="utf-8")
    order = []

    def transcriber(*args, **kwargs):
        order.append("transcribe")
        return [_word()]

    def script_aligner(words, path):
        order.append("script")
        return words

    def numeric(words):
        order.append("numeric")
        return list(words)

    def acoustic(path, words, **kwargs):
        order.append("align")
        return words

    def transcript(words):
        order.append("transcript")
        return list(words)

    with patch(
        "magic_hour_subtitles._2_speech.canonical_speech.align_to_script", side_effect=script_aligner
    ), patch(
        "magic_hour_subtitles._2_speech.canonical_speech.normalize_numeric_words", side_effect=numeric
    ), patch(
        "magic_hour_subtitles._2_speech.canonical_speech.normalize_transcript_words",
        side_effect=transcript,
    ):
        build_canonical_speech_plan(
            audio,
            audio,
            language="en",
            prompt=None,
            model_size="model",
            device="cpu",
            compute_type="int8",
            cpu_model_size=None,
            speech_timing=True,
            transcript_path=script,
            transcribe_fn=transcriber,
            align_words_fn=acoustic,
        )

    assert order == ["transcribe", "script", "numeric", "align", "transcript"]


def test_empty_transcript_is_valid_and_skips_alignment(tmp_path):
    aligner = Mock()
    plan = _build(tmp_path, [], speech_timing=True, align_words_fn=aligner)

    assert plan.words == ()
    assert plan.provenance.alignment_state == "empty_transcript"
    assert not plan.provenance.alignment_applied
    aligner.assert_not_called()


def test_script_correction_records_content_hash(tmp_path):
    script = tmp_path / "script.txt"
    content = b"Corrected words"
    script.write_bytes(content)
    plan = _build(tmp_path, [_word()], transcript_path=script)

    assert plan.provenance.script_correction_applied
    assert plan.provenance.script_content_hash == hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize(
    ("speech_timing", "language", "state", "applied"),
    (
        (False, "en", "disabled", False),
        (True, "en", "applied", True),
        (True, "es", "unsupported_language", False),
    ),
)
def test_alignment_applied_and_skipped_provenance(
    tmp_path, speech_timing, language, state, applied
):
    aligner = Mock(side_effect=lambda _path, words, **_kwargs: words)
    plan = _build(
        tmp_path,
        [_word()],
        speech_timing=speech_timing,
        language=language,
        align_words_fn=aligner,
    )

    assert plan.provenance.alignment_state == state
    assert plan.provenance.alignment_applied is applied
    assert aligner.call_count == int(speech_timing)


@pytest.mark.parametrize(("speech", "vad_filter"), (([{"start": 0, "end": 16000}], True), ([], False)))
def test_auto_language_is_detected_on_speech_and_explicit_code_is_kept(speech, vad_filter):
    model = Mock()
    model.detect_language.return_value = ("es", .98, [])
    with patch("faster_whisper.audio.decode_audio", return_value=np.zeros(16000)), \
         patch("faster_whisper.vad.get_speech_timestamps", return_value=speech):
        assert _resolve_language(model, Path("audio.mp3"), "auto") == "es"
        assert _resolve_language(model, Path("audio.mp3"), "en") == "en"
    model.detect_language.assert_called_once()
    assert model.detect_language.call_args.kwargs["vad_filter"] is vad_filter


def test_detected_language_drives_prompt_and_provenance(tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    with patch("magic_hour_subtitles._2_speech.transcription._cuda_available", return_value=True), \
         patch("magic_hour_subtitles._2_speech.transcription._load_model"), \
         patch("magic_hour_subtitles._2_speech.transcription._resolve_language", return_value="es"), \
         patch("magic_hour_subtitles._2_speech.transcription._transcribe_with_model",
               return_value=[_word()]) as decode:
        result = transcribe_with_provenance(audio)

    assert decode.call_args.args[2] == "es"
    assert result.language == "es"
    assert result.prompt_fingerprint is None


def test_speech_plan_uses_detected_language(tmp_path):
    detected = TranscriptionResult((_word(),), "faster-whisper", "test", "large-v3-turbo",
                                   "cuda", "float16", None, language="es")
    with patch("magic_hour_subtitles._2_speech.canonical_speech.transcribe_with_provenance",
               return_value=detected):
        plan = _build(tmp_path, [], language="auto", speech_timing=True, transcribe_fn=None,
                      align_words_fn=lambda _path, words, **_kwargs: words)

    assert plan.language == plan.provenance.language == "es"
    assert plan.provenance.alignment_state == "unsupported_language"


def test_auto_language_without_detection_keeps_english_default(tmp_path):
    plan = _build(tmp_path, [_word()], language="auto")

    assert plan.language == "en"


def test_numeric_and_acronym_normalization_preserves_existing_output(tmp_path):
    words = [
        _word("14", 0.0, 0.2),
        _word(",000", 0.2, 0.4),
        _word("G", 0.5, 0.6),
        _word("P", 0.61, 0.7),
        _word("U", 0.71, 0.8),
    ]
    plan = _build(tmp_path, words)

    assert [word.text for word in plan.words] == ["14,000", "GPU"]
    assert [word.index for word in plan.words] == [0, 1]


def test_cuda_unavailable_records_effective_cpu_fallback(tmp_path):
    audio = tmp_path / "audio.mp3"
    audio.write_bytes(b"audio")
    with patch(
        "magic_hour_subtitles._2_speech.transcription._cuda_available", return_value=False
    ), patch("magic_hour_subtitles._2_speech.transcription._load_model"), patch(
        "magic_hour_subtitles._2_speech.transcription._transcribe_with_model", return_value=[_word()]
    ):
        with pytest.warns(RuntimeWarning):
            result = transcribe_with_provenance(
                audio,
                model_size="large-requested",
                device="cuda",
                compute_type="float16",
                cpu_model_size="small-fallback",
                language="en",
            )

    assert result.effective_model == "small-fallback"
    assert result.effective_device == "cpu"
    assert result.effective_compute_type == "int8"


def test_prompt_fingerprint_uses_effective_truncated_prompt(tmp_path):
    prompt = "x" * (PROMPT_CHAR_LIMIT + 50)
    expected = hashlib.sha256(prompt[:PROMPT_CHAR_LIMIT].encode()).hexdigest()

    assert prompt_fingerprint(prompt) == expected
    plan = _build(tmp_path, [_word()], prompt=prompt)
    assert plan.provenance.prompt_fingerprint == expected


def test_asr_and_alignment_failures_still_propagate(tmp_path):
    with pytest.raises(RuntimeError, match="asr failed"):
        _build(tmp_path, [], transcribe_fn=Mock(side_effect=RuntimeError("asr failed")))
    with pytest.raises(RuntimeError, match="alignment failed"):
        _build(
            tmp_path,
            [_word()],
            speech_timing=True,
            align_words_fn=Mock(side_effect=RuntimeError("alignment failed")),
        )


def test_builder_does_not_invoke_post_canonical_speech_stages(tmp_path):
    with patch("magic_hour_subtitles._2_speech.caption_chunker.chunk_words") as chunk, patch(
        "magic_hour_subtitles._2_speech.prosody.extract_audio_prosody"
    ) as prosody, patch(
        "magic_hour_subtitles._2_speech.prominence.analyze_word_prominence"
    ) as prominence:
        _build(tmp_path, [_word()])

    chunk.assert_not_called()
    prosody.assert_not_called()
    prominence.assert_not_called()


def test_recovery_routing_is_bounded_and_leaves_clean_speech_on_primary():
    clean = [_word('voice', i, i + .2) for i in range(10)]
    assert _uncertain_windows(clean, 45.) == ()
    weak = [_word('noise', i, i + .2, alignment_score=.02) for i in (13., 14., 15., 39., 40., 41.)]
    assert _uncertain_windows([*clean, *weak], 45.) == ((0., 30.), (30., 45.))
    assert _uncertain_windows(weak, 30.) == ((0., 30.),)


def test_context_gate_keeps_real_question_under_music_but_rejects_unsupported_word():
    question = [_word("What's", 43.52, 43.74, alignment_score=.18, confidence=.4),
                _word('your', 43.74, 43.84, alignment_score=.05, confidence=.3),
                _word('name?', 43.84, 44., alignment_score=.12, confidence=.9)]
    hallucination = _word('choke.', 25., 25.3, alignment_score=.02, confidence=.2)
    assert _unsupported_word_indices([hallucination, *question]) == {0}


def test_cached_recovery_does_not_download_or_apply_destructive_vad(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from magic_hour_subtitles._2_speech.transcription import recover_uncertain_windows
    model = Mock()
    model.transcribe.return_value = (iter([SimpleNamespace(start=1., end=1.2,
        no_speech_prob=.01, avg_logprob=-.2,
        words=[SimpleNamespace(word='tail', start=1., end=1.2, probability=.9)])]), None)
    with patch('magic_hour_subtitles._2_speech.transcription._load_model', return_value=model) as load, \
         patch('faster_whisper.audio.decode_audio', return_value=np.zeros(45*16000)):
        result = recover_uncertain_windows(tmp_path/'audio.mp4', ((30., 45.),), language='en')
    load.assert_called_once_with('large-v3-turbo', 'cpu', 'int8', local_files_only=True)
    assert result.words[0].start == 31.
    assert result.effective_model == 'large-v3-turbo'
    assert result.segments[0][:2] == (31., 31.2)
    assert model.transcribe.call_args.kwargs['vad_filter'] is False
    assert model.transcribe.call_args.kwargs['temperature'] == 0.


def test_recovery_omission_preserves_corroborated_vocals_but_not_vad_only_music():
    vocals = [_word(t, 13 + i * .2, 13.2 + i * .2) for i, t in enumerate(('I', 'know', 'how', 'to', 'hold.'))]
    invented = [_word(t, 26 + i * .2, 26.2 + i * .2) for i, t in enumerate(('all', 'in', 'my', 'eyes.'))]
    recovery = [_word('more.', 12.5, 13.), _word('You', 19.4, 19.8), _word("can't", 19.8, 20.2)]
    merged = _merge_recovery_words(vocals, [*vocals, *invented], recovery)
    assert [w.text for w in merged] == ['more.', 'I', 'know', 'how', 'to', 'hold.', 'You', "can't"]


def test_recovery_alternative_at_same_occurrence_is_not_duplicated():
    words = [_word(t, i * .2, .2 + i * .2) for i, t in enumerate(('This', 'robot', 'runs.'))]
    assert _merge_recovery_words(words, words, words) == words


@pytest.mark.parametrize('empty_recovery', [False, True])
def test_builder_keeps_primary_phrase_in_empty_part_of_recovery_window(tmp_path, empty_recovery):
    import numpy as np
    from magic_hour_subtitles._2_speech.transcription import TranscriptionResult
    omitted = [_word(t, 3 + i * .2, 3.2 + i * .2, alignment_score=.05)
               for i, t in enumerate(('Keep', 'this', 'phrase.'))]
    replaced = [_word('Wrong', 12., 12.2), _word('phrase.', 12.2, 12.4)]
    outside = [_word('Outside.', 31., 31.2)]
    evidence = ((3., 12.4, .01, -.2, True),)
    primary = TranscriptionResult(tuple([*omitted, *replaced, *outside]), 'faster-whisper', 'test',
                                  'distil-large-v3', 'cuda', 'float16', None, evidence)
    recovered = [] if empty_recovery else [_word('Recovered.', 12.1, 12.4)]
    recovery = TranscriptionResult(tuple(recovered), 'faster-whisper', 'test',
                                   'large-v3-turbo', 'cpu', 'int8', None)
    corroboration = TranscriptionResult((), 'faster-whisper', 'test',
                                       'distil-large-v3', 'cuda', 'float16', None)
    with patch('magic_hour_subtitles._2_speech.canonical_speech.transcribe_with_provenance',
               side_effect=[primary, corroboration]), \
         patch('magic_hour_subtitles._2_speech.canonical_speech.recover_uncertain_windows', return_value=recovery) as recovery_decoder, \
         patch('faster_whisper.audio.decode_audio', return_value=np.zeros(35 * 16000)):
        plan = _build(tmp_path, [], speech_timing=True, transcribe_fn=None,
                      align_words_fn=lambda path, words, **kwargs: words)
    expected = [w.text for w in omitted] + (
        [w.text for w in replaced] if empty_recovery else ['Recovered.']) + ['Outside.']
    assert [w.text for w in plan.words] == expected
    assert plan.provenance.recovery_windows == ((0., 30.),)
    assert recovery_decoder.call_args.kwargs['primary_words'] == primary.words


def test_recovery_word_spanning_primary_phrase_replaces_it_without_duplicate():
    primary = [_word('Wrong', 1., 1.2), _word('phrase.', 1.2, 1.4)]
    recovery = [_word('Replacement.', .9, 1.5)]
    assert _merge_recovery_words(primary, primary, recovery) == recovery


def test_primary_phrase_crossing_recovery_window_edge_keeps_words_before_it():
    # Spider-Man vs Hulk: the 30-60 s recovery block starts mid-sentence, so it
    # hears only "monster that lives inside you"; the opening was never re-decoded.
    texts = "Both fighting a losing battle against the monster that lives inside you.".split()
    primary = [_word(t, 27.1 + .4 * i, 27.4 + .4 * i) for i, t in enumerate(texts)]
    recovery = [_word(t, 30.0 + .35 * i, 30.3 + .35 * i)
                for i, t in enumerate("monster that lives inside you".split())]
    merged = _merge_recovery_words(primary, [], recovery, windows=((30., 60.),))
    # Recovered words keep the primary's punctuation at the same occurrence ("you.").
    assert [w.text for w in merged] == texts
    # Without window bounds the old behavior (whole phrase replaced) is unchanged.
    assert [w.text for w in _merge_recovery_words(primary, [], recovery)] == texts[7:]


def test_recovery_omission_inside_a_long_lyric_phrase_keeps_the_primary_words():
    # Kaiju No. 8 ending ("Nobody", OneRepublic): unpunctuated lyrics make one
    # 150-word primary phrase, every 30 s window goes to recovery, and the
    # recovery decode hears nothing from 29.8 s to 61.5 s. That hole is an
    # omission, not a no-speech verdict: its primary words stay.
    texts = [f"w{i}" for i in range(70)]
    # Back-to-back sung words: no pause splits the phrase.
    primary = [_word(t, i * 1., i * 1. + .9) for i, t in enumerate(texts)]
    heard = [*range(0, 30), *range(62, 70)]
    recovery = [_word(texts[i], i * 1. + .05, i * 1. + .85) for i in heard]
    windows = ((0., 30.), (30., 60.), (60., 90.))
    merged = _merge_recovery_words(primary, [], recovery, windows=windows)
    assert [w.text for w in merged] == texts
    # Words next to recovered speech are still the recovery's, never doubled.
    assert merged[29] is not primary[29] and merged[62] is not primary[62]
    assert merged[31] is primary[31] and merged[60] is primary[60]


def test_recovery_in_gap_between_primary_phrases_preserves_both():
    primary = [_word('First.', 1., 1.2), _word('Second.', 3., 3.2)]
    recovery = [_word('Between.', 2., 2.2)]
    assert _merge_recovery_words(primary, [], recovery) == [primary[0], recovery[0], primary[1]]


def test_builder_records_corroboration_and_retains_omitted_speech(tmp_path):
    import numpy as np
    from magic_hour_subtitles._2_speech.transcription import TranscriptionResult
    vocals = [_word(t, 13 + i * .2, 13.2 + i * .2, alignment_score=.05)
              for i, t in enumerate(('I', 'know', 'how', 'to', 'hold.'))]
    evidence = ((13., 14., .01, -.2, True),)
    primary = TranscriptionResult(tuple(vocals), 'faster-whisper', 'test',
                                  'distil-large-v3', 'cuda', 'float16', None, evidence)
    tail = _word('question?', 23., 23.3)
    recovery = TranscriptionResult((tail,), 'faster-whisper', 'test',
                                   'large-v3-turbo', 'cpu', 'int8', None, ((23., 23.3, .01, -.2, True),))
    with patch('magic_hour_subtitles._2_speech.canonical_speech.transcribe_with_provenance',
               side_effect=[primary, primary]) as decoder, \
         patch('magic_hour_subtitles._2_speech.canonical_speech.recover_uncertain_windows', return_value=recovery), \
         patch('faster_whisper.audio.decode_audio', return_value=np.zeros(25 * 16000)):
        plan = _build(tmp_path, [], speech_timing=True, transcribe_fn=None,
                      align_words_fn=lambda path, words, **kwargs: words)
    assert [w.text for w in plan.words] == [w.text for w in vocals] + ['question?']
    assert plan.provenance.corroboration_segments == evidence
    assert decoder.call_args.kwargs['speech_timing'] is False
    assert decoder.call_args.kwargs['vad_parameters'] == {'min_silence_duration_ms': 100, 'speech_pad_ms': 30}


def test_timing_crop_cannot_add_text_or_move_repeated_word_to_earlier_occurrence():
    from magic_hour_subtitles._2_speech.transcription import _retime_agreed_words
    words = [_word('Watch', 23.8, 24.2), _word('Me.', 24.38, 25.78)]
    candidate = [_word('Watch', 23.8, 24.2), _word('Me.', 25.5, 25.78), _word('invented', 26., 26.2)]
    result = _retime_agreed_words(words, candidate)
    assert [w.text for w in result] == ['Watch', 'Me.']
    assert result[1].start == 25.5
    earlier = [_word('Me.', 22.8, 23.34)]
    assert _retime_agreed_words(words, earlier) == words


def test_recovery_repetition_loop_is_dropped_and_blocks_primary_music_words():
    from magic_hour_subtitles._2_speech.transcription import split_repetition_loops
    loop = [_word(t, 43. + i * .3, 43.2 + i * .3) for i, t in enumerate(('No,', 'no,', 'no,', 'no.'))]
    real = [_word(t, 40. + i * .2, 40.2 + i * .2) for i, t in enumerate(('Uh', '-huh.'))]
    primary = [*real, _word('Noise,', 42.9, 43.3), _word('noise,', 43.9, 44.3), _word('and', 44.8, 44.9),
               _word('more.', 44.9, 45.1)]
    kept, loops = split_repetition_loops([*real, *loop], primary_words=primary)
    assert kept == real and loops == [(43., 44.1, 'No, no, no, no.')]
    # Three repeats is ordinary speech ("no, no, no") and stays.
    three = loop[:3]
    assert split_repetition_loops(three) == (three, [])
    # Primary music words inside the looped span do not come back.
    merged = _merge_recovery_words(primary, [], kept, ((43., 44.1),))
    assert [w.text for w in merged] == ['Uh', '-huh.', 'and', 'more.']


@pytest.mark.parametrize('offset', [-.2, 0., .2])
def test_primary_agreement_preserves_genuine_repeated_speech(offset):
    from dataclasses import replace
    from magic_hour_subtitles._2_speech.transcription import split_repetition_loops
    repeated = [_word(t, 10. + i * .2, 10.15 + i * .2)
                for i, t in enumerate(('go,', 'go,', 'go,', 'go!'))]
    primary = [replace(w, text=w.text.upper(), start=w.start + offset, end=w.end + offset)
               for w in repeated]
    assert split_repetition_loops(repeated, primary_words=primary) == (repeated, [])


@pytest.mark.parametrize('primary_spec', [
    [('go', 1.), ('go', 1.2), ('go', 1.4), ('go', 1.6)],  # another occurrence
    [('go', 10.), ('go', 10.2), ('go', 10.4)],             # fewer than four
    [('go', 10.), ('go', 10.2), ('away', 10.3), ('go', 10.4), ('go', 10.6)],
])
def test_unagreed_recovery_repetitions_remain_rejected(primary_spec):
    from magic_hour_subtitles._2_speech.transcription import split_repetition_loops
    repeated = [_word('go,', 10. + i * .2, 10.15 + i * .2) for i in range(4)]
    primary = [_word(t, s, s + .1) for t, s in primary_spec]
    kept, loops = split_repetition_loops(repeated, primary_words=primary)
    assert kept == [] and len(loops) == 1


@pytest.mark.parametrize('corroborated', [False, True])
def test_rejected_interval_keeps_nonoverlapping_words_of_a_phrase(corroborated):
    primary = [_word('Actual', 0., .2), _word('speech', .3, .5), _word('continues.', .6, .8)]
    corroboration = primary if corroborated else []
    assert _merge_recovery_words(primary, corroboration, [], ((.35, .45),)) == [primary[0], primary[2]]
    # An interval between words overlaps the phrase's envelope, but no word.
    assert _merge_recovery_words(primary, corroboration, [], ((.2, .3),)) == primary


def test_recovery_pass_receives_primary_repetition_evidence(tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from magic_hour_subtitles._2_speech.transcription import recover_uncertain_windows
    repeated = [_word('Go!', 31. + i * .2, 31.15 + i * .2) for i in range(4)]
    segment = SimpleNamespace(start=1., end=1.8, no_speech_prob=.01, avg_logprob=-.2,
        words=[SimpleNamespace(word=w.text, start=w.start - 30., end=w.end - 30., probability=.9)
               for w in repeated])
    model = Mock()
    model.transcribe.return_value = ([segment], None)
    with patch('magic_hour_subtitles._2_speech.transcription._load_model', return_value=model), \
         patch('faster_whisper.audio.decode_audio', return_value=np.zeros(45 * 16000)):
        result = recover_uncertain_windows(tmp_path / 'audio.mp4', ((30., 45.),),
                                           language='en', primary_words=repeated)
    assert [w.text for w in result.words] == [w.text for w in repeated]
    assert result.rejected_loops == ()


def _decode(*segments):
    """A fake decode: (words as (text, start, end), avg_logprob, compression_ratio) per segment."""
    from types import SimpleNamespace
    return [SimpleNamespace(start=words[0][1], end=words[-1][2], no_speech_prob=.0, avg_logprob=logprob,
                            compression_ratio=ratio,
                            words=[SimpleNamespace(word=f' {t}', start=a, end=b, probability=.9)
                                   for t, a, b in words])
            for words, logprob, ratio in segments], None


def _recover(tmp_path, decodes):
    from magic_hour_subtitles._2_speech.transcription import recover_uncertain_windows
    model = Mock()
    model.transcribe.side_effect = decodes
    with patch('magic_hour_subtitles._2_speech.transcription._load_model', return_value=model), \
         patch('faster_whisper.audio.decode_audio', return_value=np.zeros(60 * 16000)):
        result = recover_uncertain_windows(tmp_path / 'audio.mp4', ((30., 60.),), language='en')
    return result, model


def _loop(start, count, spacing):
    return ([('whoa,', start + i * spacing, start + i * spacing + .1) for i in range(count)], -.1, 30.)


def test_long_rejected_loop_is_decoded_again_from_the_first_restart_that_does_not_loop(tmp_path):
    # Comedy short: shouting at the window start held the decoder in one word for
    # 20 s. Times in each fake decode are relative to the audio it was given.
    first = _decode(_loop(0., 100, .2))
    still_looping = _decode(_loop(0., 20, .2))              # restart at 35 s
    heard = _decode(([('switched', 7., 7.4), ('bodies!', 7.5, 7.9)], -.68, .8),  # restart at 40 s
                    ([('Thanks.', 8.5, 8.9)], -1.3, .8),    # under the confidence limit
                    ([('Bye.', 15., 15.4)], -.2, .8))       # after the loop's span
    result, model = _recover(tmp_path, [first, still_looping, heard])
    assert [(w.text, w.start) for w in result.redecoded_words] == [('switched', 47.), ('bodies!', 47.5)]
    assert result.words == () and len(result.rejected_loops) == 1
    assert [len(call.args[0]) / 16000 for call in model.transcribe.call_args_list] == [30., 25., 20.]
    assert all(call.kwargs['temperature'] == 0. for call in model.transcribe.call_args_list)


def test_short_rejected_loop_is_not_decoded_again(tmp_path):
    result, model = _recover(tmp_path, [_decode(_loop(0., 20, .4))])  # 7.7 s
    assert result.redecoded_words == () and model.transcribe.call_count == 1


def test_loop_that_every_restart_repeats_adds_nothing(tmp_path):
    # Repetition shows either as a rejected run or as a segment's compression ratio.
    looping = _decode(_loop(0., 20, .2))
    compressed = _decode(([('la', 1., 1.4)], -.2, 5.))
    result, model = _recover(tmp_path, [_decode(_loop(0., 60, .2)), looping, compressed])  # 11.9 s
    assert result.redecoded_words == () and model.transcribe.call_count == 2


def test_builder_keeps_words_redecoded_inside_a_rejected_loop(tmp_path):
    from magic_hour_subtitles._2_speech.transcription import TranscriptionResult
    before = _word('Stop.', 1., 1.4, alignment_score=.05)
    stuck = [_word('oh,', 5. + i, 5.8 + i, alignment_score=.05) for i in range(20)]
    primary = TranscriptionResult((before, *stuck), 'faster-whisper', 'test', 'distil-large-v3',
                                  'cuda', 'float16', None, ((1., 25., .01, -.2, True),))
    recovery = TranscriptionResult((), 'faster-whisper', 'test', 'large-v3-turbo', 'cpu', 'int8', None,
                                   rejected_loops=((5., 25., 'whoa, ' * 20),),
                                   redecoded_words=(_word('Wait!', 17., 17.4),))
    silent = TranscriptionResult((), 'faster-whisper', 'test', 'distil-large-v3', 'cuda', 'float16', None)
    with patch('magic_hour_subtitles._2_speech.canonical_speech.transcribe_with_provenance',
               side_effect=[primary, silent]), \
         patch('magic_hour_subtitles._2_speech.canonical_speech.recover_uncertain_windows',
               return_value=recovery), \
         patch('magic_hour_subtitles._2_speech.canonical_speech._uncertain_windows',
               return_value=((0., 30.),)), \
         patch('faster_whisper.audio.decode_audio', return_value=np.zeros(30 * 16000)):
        plan = _build(tmp_path, [], speech_timing=True, transcribe_fn=None,
                      align_words_fn=lambda path, words, **kwargs: words)
    assert [w.text for w in plan.words] == ['Stop.', 'Wait!']


def _timed_words(tmp_path, words, schema="timed-words.v1"):
    import json
    path = tmp_path / "words.json"
    path.write_text(json.dumps({"schema_version": schema, "words": words}), encoding="utf-8")
    return path


def test_supplied_timed_words_replace_asr_but_are_still_aligned(tmp_path):
    path = _timed_words(tmp_path, [{"text": "Hello", "start": 0.1, "end": 0.4},
                                   {"text": "there", "start": 0.5, "end": 0.9, "confidence": 0.2}])
    transcriber = Mock(side_effect=AssertionError("ASR must not run"))
    # A weak CTC score that would delete a decoded word; supplied words are authoritative.
    aligner = Mock(side_effect=lambda _path, words, **_kw: [
        Word(w.text, w.start + .01, w.end, confidence=w.confidence, asr_start=w.asr_start,
             asr_end=w.asr_end, alignment_score=.01, alignment_source="wav2vec2-ctc") for w in words])

    plan = _build(tmp_path, [], supplied_words_path=path, transcribe_fn=transcriber,
                  speech_timing=True, align_words_fn=aligner)

    transcriber.assert_not_called()
    assert aligner.call_count == 1
    assert [w.text for w in plan.words] == ["Hello", "there"]
    assert plan.words[0].start == pytest.approx(.11)
    assert plan.provenance.asr_engine == "supplied"
    assert plan.provenance.alignment_state == "applied"
    assert plan.provenance.rejected_words == () and plan.provenance.recovery_windows == ()
    assert plan.provenance.supplied_words_hash == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(("words", "schema", "message"), (
    ([{"text": "a", "start": 0., "end": .2}], "other.v1", "schema_version"),
    ([], "timed-words.v1", "non-empty"),
    ([{"text": "a", "start": .5, "end": .2}], "timed-words.v1", "start <= end"),
    ([{"text": "a", "start": .5, "end": .6}, {"text": "b", "start": .1, "end": .2}],
     "timed-words.v1", "before the previous"),
    ([{"text": " ", "start": 0., "end": .2}], "timed-words.v1", "empty text"),
    ([{"text": "a", "start": 0.}], "timed-words.v1", "needs text, start and end"),
    ([{"text": "a", "start": 0., "end": .1, "confidence": 2}], "timed-words.v1", "confidence"),
))
def test_invalid_supplied_timed_words_fail_with_context(tmp_path, words, schema, message):
    from magic_hour_subtitles._2_speech.canonical_speech import load_supplied_words

    with pytest.raises(ValueError, match=message):
        load_supplied_words(_timed_words(tmp_path, words, schema))


def test_supplied_timed_words_cannot_be_combined_with_a_script(tmp_path):
    from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig

    path = _timed_words(tmp_path, [{"text": "a", "start": 0., "end": .2}])
    with pytest.raises(ValueError, match="cannot be combined"):
        _build(tmp_path, [], supplied_words_path=path, transcript_path=path)
    with pytest.raises(ValueError, match="cannot be combined"):
        PipelineConfig("in.mp4", "out.mp4", StyleConfig(), LayoutConfig(),
                       transcript_path=path, timed_words_path=path)


def test_align_emissions_supports_accented_latin():
    import numpy as np
    from magic_hour_subtitles._2_speech.alignment import _align_emissions
    vocab = {"|": 0, "A": 1, "B": 2, "C": 3, "E": 4, "F": 5, "N": 6, "O": 7, "R": 8, "S": 9, "U": 10, "M": 11, "H": 12}
    words = [_word("Café", 0.0, 0.5), _word("Señor", 0.5, 1.0), _word("München", 1.0, 1.5)]
    log_probs = np.zeros((40, len(vocab)), dtype=np.float32)
    frame_times = np.linspace(0.0, 1.5, 40)
    aligned = _align_emissions(words, log_probs, frame_times, 0.05, vocab, blank=0)
    assert len(aligned) == 3
    assert [w.text for w in aligned] == ["Café", "Señor", "München"]


@pytest.mark.parametrize("text", ["你好", "hello界", "🙂", "!!!"])
def test_alignment_rejects_unsupported_words_instead_of_fabricating_acoustic_evidence(text):
    import numpy as np
    from magic_hour_subtitles._2_speech.alignment import _align_emissions
    vocab = {"|": 0, **{c: i + 1 for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}}
    # Strong A emissions must never become evidence for an unrelated token.
    log_probs = np.full((40, len(vocab)), -20.)
    log_probs[:, vocab["A"]] = 0.
    with pytest.raises(ValueError, match="spoken English spelling"):
        _align_emissions([_word(text, 0., .5)], log_probs, np.arange(40) * .02, .02, vocab, 0)



def test_supplied_speaker_identity_survives_canonical_conversion(tmp_path):
    from magic_hour_subtitles._2_speech.canonical_speech import load_supplied_words
    path = _timed_words(tmp_path, [{"text": "Hello", "start": .1, "end": .3, "speaker_id": "host"},
                                   {"text": "Thanks", "start": .3, "end": .5, "speaker_id": "guest"}])
    transcription, _ = load_supplied_words(path)
    words = transcription.words
    for index, word in enumerate(words):
        assert CanonicalWord.from_legacy(index, word).to_legacy() == word
    assert [w.speaker_id for w in words] == ["host", "guest"]

def test_recovered_words_keep_the_primary_punctuation_and_case():
    primary = [_word('things,', 1., 1.2), _word('okay?', 1.2, 1.4), _word('Clearly,', 1.6, 1.9)]
    recovery = [_word('things', 1.02, 1.2), _word('okay', 1.21, 1.4), _word('clearly', 1.62, 1.9),
                _word('wow', 2.5, 2.7)]
    merged = _merge_recovery_words(primary, primary, recovery)
    assert [w.text for w in merged] == ['things,', 'okay?', 'Clearly,', 'wow']
    assert [w.start for w in merged] == [w.start for w in recovery]


def _segment(start, end, *words, no_speech=.01, logprob=-.2):
    from types import SimpleNamespace
    return SimpleNamespace(start=start, end=end, no_speech_prob=no_speech, avg_logprob=logprob,
                           text="".join(t for t, _a, _b in words),
                           words=[SimpleNamespace(word=t, start=a, end=b, probability=.9) for t, a, b in words])


def _opening_model(main, opening):
    """A decoder whose full-file decode returns ``main`` and whose cropped-audio decode returns ``opening``."""
    model = Mock()
    model.transcribe.side_effect = lambda audio, **kw: (iter(main if isinstance(audio, str) else opening), None)
    return model


def test_a_short_opening_line_the_main_decode_skipped_is_recovered(tmp_path):
    from magic_hour_subtitles._2_speech.transcription import _transcribe_with_model
    main = [_segment(.6, 2., (" I'd", .6, 1.08), (" say", 1.08, 1.24))]
    opening = [_segment(0., .5, (" Close", 0., .22), (" to", .22, .36), (" them.", .36, .48))]
    model = _opening_model(main, opening)
    with patch('faster_whisper.audio.decode_audio', return_value=np.zeros(40 * 16000, np.float32)), \
         patch('faster_whisper.vad.get_speech_timestamps', return_value=[{'start': 0, 'end': 8000}]):
        words = _transcribe_with_model(model, tmp_path / 'audio.wav', 'en', None, speech_timing=True)
    assert [w.text for w in words] == ['Close', 'to', 'them.', "I'd", 'say']
    # The opening stretch is decoded alone, with the main decode's settings.
    cropped = model.transcribe.call_args_list[1]
    assert len(cropped.args[0]) == round(.6 * 16000)
    assert cropped.kwargs['initial_prompt'] == model.transcribe.call_args_list[0].kwargs['initial_prompt']


def test_no_opening_decode_without_speech_or_when_words_start_at_once(tmp_path):
    from magic_hour_subtitles._2_speech.transcription import _transcribe_with_model
    late = [_segment(2., 3., (" Hello.", 2., 2.4))]
    music = _opening_model(late, [_segment(0., 1., (" Thank", 0., .4), (" you.", .4, .8))])
    with patch('faster_whisper.audio.decode_audio', return_value=np.zeros(40 * 16000, np.float32)), \
         patch('faster_whisper.vad.get_speech_timestamps', return_value=[]):
        words = _transcribe_with_model(music, tmp_path / 'audio.wav', 'en', None, speech_timing=True)
    assert [w.text for w in words] == ['Hello.'] and music.transcribe.call_count == 1
    prompt = _opening_model([_segment(.1, 1., (" Hello.", .1, .5))], [])
    with patch('faster_whisper.audio.decode_audio', return_value=np.zeros(40 * 16000, np.float32)), \
         patch('faster_whisper.vad.get_speech_timestamps', return_value=[]):
        words = _transcribe_with_model(prompt, tmp_path / 'audio.wav', 'en', None, speech_timing=True)
    assert [w.text for w in words] == ['Hello.'] and prompt.transcribe.call_count == 1


def test_a_weak_opening_decode_adds_nothing(tmp_path):
    from magic_hour_subtitles._2_speech.transcription import _transcribe_with_model
    model = _opening_model([_segment(2., 3., (" Hello.", 2., 2.4))],
                           [_segment(0., 1., (" Thank", 0., .4), (" you.", .4, .8), no_speech=.8, logprob=-1.3)])
    with patch('faster_whisper.audio.decode_audio', return_value=np.zeros(40 * 16000, np.float32)), \
         patch('faster_whisper.vad.get_speech_timestamps', return_value=[{'start': 0, 'end': 16000}]):
        words = _transcribe_with_model(model, tmp_path / 'audio.wav', 'en', None, speech_timing=True)
    assert [w.text for w in words] == ['Hello.']


def test_speech_the_decoder_skipped_mid_clip_is_recovered(tmp_path):
    from magic_hour_subtitles._2_speech.transcription import _transcribe_with_model
    main = [_segment(0., 1., (" Airflow.", 0., 1.)), _segment(7., 8., (" This", 7., 8.))]
    skipped = [_segment(0., 3., (" Come", 0., .6), (" on.", .6, 1.1))]
    junk = [_segment(0., 1., (" No.", 0., .4), logprob=-1.1)]
    growl = [_segment(0., 3., (" Grrr", 0., 3.))]
    growl[0].compression_ratio = 9.
    spoken = [{'start': 0, 'end': 8 * 16000}]

    def run(crop, language='en', speech_timing=True, **kwargs):
        model = _opening_model(main, crop)
        with patch('faster_whisper.audio.decode_audio', return_value=np.zeros(9 * 16000, np.float32)),              patch('faster_whisper.vad.get_speech_timestamps', return_value=spoken):
            words = _transcribe_with_model(model, tmp_path / 'audio.wav', language, None,
                                           speech_timing=speech_timing, **kwargs)
        return model, [(w.text, round(w.start, 2)) for w in words]

    model, words = run(skipped)
    # Only the uncovered stretch is decoded alone, and its times are the clip's.
    assert words == [('Airflow.', 0.), ('Come', 1.3), ('on.', 1.9), ('This', 7.)]
    assert len(model.transcribe.call_args_list[1].args[0]) == round(5.4 * 16000)
    kept = [('Airflow.', 0.), ('This', 7.)]
    assert run(junk)[1] == kept
    assert run(growl)[1] == kept
    # Other languages and VAD-filtered decodes are left as decoded.
    for model, words in (run(skipped, language='hi'),
                         run(skipped, speech_timing=False, vad_parameters={'speech_pad_ms': 30})):
        assert words == kept and model.transcribe.call_count == 1


def test_a_short_phrase_both_decodes_heard_survives_a_recovery_that_skipped_it():
    # An interview clip: the first and VAD decodes both heard "Step one,"; the
    # recovery decode skipped it, in a pause too short to count as an omission.
    def words(*rows):
        return [_word(t, a, b) for t, a, b in rows]

    primary = words(('as', 57.6, 57.74), ('well.', 57.74, 57.9), ('Step', 58.12, 58.26), ('one,', 58.26, 58.6),
                    ('making', 59.04, 59.66), ('the', 59.66, 59.86), ('glass', 59.86, 60.34))
    seen_again = words(('as', 57.6, 57.74), ('well.', 57.74, 57.9), ('Step', 58.12, 58.26), ('one,', 58.26, 58.6),
                       ('making', 59.29, 59.67), ('the', 59.67, 59.87), ('glass', 59.87, 60.34))
    recovery = words(('as', 57.6, 57.74), ('well', 57.74, 57.9), ('making', 59.29, 59.67),
                     ('the', 59.67, 59.87), ('glass', 59.87, 60.34))

    def merged(second_view):
        return [w.text for w in _merge_recovery_words(primary, second_view, recovery, windows=((30., 60.),))]

    assert merged(seen_again) == ['as', 'well.', 'Step', 'one,', 'making', 'the', 'glass']
    # One decode alone is not enough, nor the same word heard at another time.
    assert merged([]) == ['as', 'well.', 'making', 'the', 'glass']
    assert merged(words(('Step', 52., 52.2), ('one,', 52.2, 52.4))) == ['as', 'well.', 'making', 'the', 'glass']
    # Where the recovery heard something else there, it still wins.
    other = [*recovery[:2], *words(('Stir', 58.1, 58.6)), *recovery[2:]]
    result = _merge_recovery_words(primary, seen_again, other, windows=((30., 60.),))
    assert [w.text for w in result] == ['as', 'well.', 'Stir', 'making', 'the', 'glass']


def test_a_doubtful_recovery_word_gives_way_to_a_confident_agreement():
    # A vlog: "step further." at the end of a 30 s block came back "step Bye-bye."
    def words(*rows):
        return [_word(t, a, b, confidence=c) for t, a, b, c in rows]

    primary = words(('step', 29.32, 29.5, 1.), ('further.', 29.5, 29.86, 1.), ('and', 30.0, 30.2, .9))
    recovery = words(('step', 29.32, 29.5, 1.), ('Bye-bye.', 29.5, 29.92, .69), ('and', 30.0, 30.2, .87))

    def merged(first=primary, second=primary, third=recovery):
        return [w.text for w in _merge_recovery_words(first, second, third, windows=((0., 30.),))]

    assert merged() == ['step', 'further.', 'and']
    # A sentence end only the recovery wrote stays on the replacement.
    bare = [primary[0], replace(primary[1], text='further'), primary[2]]
    assert merged(first=bare, second=bare) == ['step', 'further.', 'and']
    # The recovery keeps its authority when it is sure, when either agreeing
    # decode is unsure or missing, and when it splits the slot differently.
    sure = [recovery[0], replace(recovery[1], confidence=.9), recovery[2]]
    assert merged(third=sure) == ['step', 'Bye-bye.', 'and']
    unsure = [primary[0], replace(primary[1], confidence=.6), primary[2]]
    assert merged(first=unsure) == ['step', 'Bye-bye.', 'and']
    assert merged(second=unsure) == ['step', 'Bye-bye.', 'and']
    assert merged(second=[]) == ['step', 'Bye-bye.', 'and']
    split = words(('step', 29.32, 29.5, 1.), ('Bye', 29.5, 29.7, .6), ('bye.', 29.7, 29.92, .6),
                  ('and', 30.0, 30.2, .87))
    assert merged(third=split) == ['step', 'Bye', 'bye.', 'and']


def test_a_doubtful_recovery_run_gives_way_to_an_agreed_run_of_the_same_length():
    # A cooking video at the end of a 30 s block: both other decodes heard
    # "I'm excited to make", the recovery "I mix to make", and the merge then
    # also kept "excited" beside "mix".
    def words(*rows):
        return [_word(t, a, b, confidence=c) for t, a, b, c in rows]

    primary = words(('reason', 149.04, 149.34, 1.), ("I'm", 149.34, 149.84, .99),
                    ('excited', 149.84, 150.1, .99), ('to', 150.1, 150.22, 1.))
    vad = words(('reason', 149.04, 149.34, 1.), ("I'm", 149.34, 149.86, .98),
                ('excited', 149.86, 150.1, .99), ('to', 150.1, 150.24, .99))
    recovery = words(('reason', 149.04, 149.4, 1.), ('I', 149.4, 149.76, .57),
                     ('mix', 149.76, 149.9, .67), ('to', 150., 150.2, .91))

    def merged(first=primary, second=vad, third=recovery):
        return [w.text for w in _merge_recovery_words(first, second, third, windows=((120., 150.),))]

    assert merged() == ['reason', "I'm", 'excited', 'to']
    # A sure recovery word in the run, an unsure or missing agreement, or a
    # different word count leaves the recovery its authority.
    sure = [*recovery[:2], replace(recovery[2], confidence=.85), recovery[3]]
    assert 'mix' in merged(third=sure)
    unsure = [*vad[:2], replace(vad[2], confidence=.6), vad[3]]
    assert 'mix' in merged(second=unsure)
    assert 'mix' in merged(second=[])
    three = [*recovery[:2], *words(('mix', 149.76, 149.84, .6), ('it', 149.84, 149.9, .6)), recovery[3]]
    assert 'mix' in merged(third=three)


def _heard(text, start, end, confidence):
    return Word(text, start, end, confidence=confidence, asr_start=start, asr_end=end)


def test_words_both_views_are_sure_of_survive_a_recovery_word_clipping_them():
    primary = [_heard("revolution", 29.32, 29.76, .99), _heard("in", 29.76, 29.90, .85),
               _heard("human", 29.90, 30.08, .99), _heard("history.", 30.08, 30.36, 1.)]
    vad = [_heard("revolution", 29.34, 29.76, 1.), _heard("in", 29.76, 29.92, .94),
           _heard("human", 29.92, 30.06, .99), _heard("history.", 30.06, 30.34, 1.)]
    recovery = [_heard("revolution", 29.30, 29.80, .98), _heard("history", 30.00, 30.36, .04)]
    merged = _merge_recovery_words(primary, vad, recovery, windows=((0., 60.),))
    assert [w.text for w in merged] == ["revolution", "in", "human", "history."]
    # One view alone, or an unsure one, leaves the recovery its authority.
    assert [w.text for w in _merge_recovery_words(primary, [], recovery, windows=((0., 60.),))] == [
        "revolution", "history."]
    unsure = [replace(w, confidence=.5) for w in vad]
    assert len(_merge_recovery_words(primary, unsure, recovery, windows=((0., 60.),))) == 2


def test_recovery_word_standing_where_a_view_said_otherwise_is_not_doubled():
    primary = [_heard("H.I.", 69.9, 70.3, .95)]
    recovery = [_heard("AGI", 69.9, 70.35, .9)]
    assert [w.text for w in _merge_recovery_words(primary, primary, recovery, windows=((60., 90.),))] == ["AGI"]


def test_recovery_doubt_does_not_lower_a_word_both_other_views_heard():
    primary = [_heard("I", 41.10, 41.22, .91)]
    vad = [_heard("I", 41.11, 41.19, .82)]
    recovery = [_heard("i", 41.10, 41.22, .38)]
    merged = _merge_recovery_words(primary, vad, recovery, windows=((30., 60.),))
    assert [(w.text, w.confidence) for w in merged] == [("I", .82)]
    assert _merge_recovery_words(primary, [], recovery, windows=((30., 60.),))[0].confidence == .38


def test_stacked_onsets_are_separated_so_every_word_gets_a_frame():
    # Real decode (Leclerc clip): "I" and "had" both stamped 3.10 s; Overdrive never drew "I".
    words = [_word("Baku.", 2.6, 2.9925), _word("I", 3.10, 3.11), _word("had", 3.10, 3.22),
             _word("a", 3.22, 3.3125)]
    fixed = separate_stacked_onsets(words)
    assert [(w.text, round(w.start, 3), round(w.end, 3)) for w in fixed] == [
        ("Baku.", 2.6, 2.993), ("I", 3.10, 3.11), ("had", 3.15, 3.22), ("a", 3.22, 3.312)]
    assert fixed[2].aligned_start == pytest.approx(3.15)
    assert fixed[2].asr_start == words[2].asr_start  # The decoder's stamp is kept as evidence.
    assert words[2].start == 3.10  # Input is not mutated.


def test_stacked_onset_moves_only_when_the_word_keeps_its_own_frame():
    too_short = [_word("I", 1.0, 1.2), _word("a", 1.0, 1.04)]
    assert separate_stacked_onsets(too_short) == too_short
    overlapping = separate_stacked_onsets([_word("we", 1.0, 1.3), _word("go", 1.02, 1.4)])
    assert [(w.start, w.end) for w in overlapping] == [(1.0, 1.05), (1.05, 1.4)]
    spaced = [_word("one", 1.0, 1.2), _word("two", 1.05, 1.3)]
    assert separate_stacked_onsets(spaced) == spaced
