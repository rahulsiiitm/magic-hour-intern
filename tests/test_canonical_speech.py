from __future__ import annotations

import hashlib
from dataclasses import FrozenInstanceError
from unittest.mock import Mock, patch

import pytest

from src._2_speech.canonical_speech import (
    NORMALIZATION_STAGES,
    SPEECH_PLAN_SCHEMA_VERSION,
    CanonicalSpeechPlan,
    CanonicalWord,
    SpeechProvenance,
    build_canonical_speech_plan,
)
from src._2_speech.transcription import (
    PROMPT_CHAR_LIMIT,
    prompt_fingerprint,
    transcribe_with_provenance,
)
from src.core.models import Word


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
        "src._2_speech.canonical_speech.align_to_script", side_effect=script_aligner
    ), patch(
        "src._2_speech.canonical_speech.normalize_numeric_words", side_effect=numeric
    ), patch(
        "src._2_speech.canonical_speech.normalize_transcript_words",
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
        "src._2_speech.transcription._cuda_available", return_value=False
    ), patch("src._2_speech.transcription._load_model"), patch(
        "src._2_speech.transcription._transcribe_with_model", return_value=[_word()]
    ):
        with pytest.warns(RuntimeWarning):
            result = transcribe_with_provenance(
                audio,
                model_size="large-requested",
                device="cuda",
                compute_type="float16",
                cpu_model_size="small-fallback",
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
    with patch("src._2_speech.caption_chunker.chunk_words") as chunk, patch(
        "src._2_speech.prosody.extract_audio_prosody"
    ) as prosody, patch(
        "src._2_speech.prominence.analyze_word_prominence"
    ) as prominence:
        _build(tmp_path, [_word()])

    chunk.assert_not_called()
    prosody.assert_not_called()
    prominence.assert_not_called()
