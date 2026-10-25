"""Voice-cluster speaker labels (_2_speech.speaker_voices) on synthetic audio."""
import numpy as np

from magic_hour_subtitles.core.models import Word


def test_voice_clustering_and_speaker_turn_split():
    from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks
    from magic_hour_subtitles._2_speech.speaker_voices import cluster_voices, fbank, label_speakers
    assert fbank(np.zeros(16000)).shape == (98, 80)
    a, b = np.eye(4)[0], np.eye(4)[1]
    assert cluster_voices(np.stack([a, a * .99 + b * .1, b, b])) == [0, 0, 1, 1]

    class Session:
        """Fake ONNX session: loud audio is one voice, quiet audio another."""
        def get_inputs(self):
            return [type('I', (), {'name': 'feats'})()]

        def run(self, _, feeds):
            loud = feeds['feats'][0].std() > 0
            return [np.array([[1., 0.] if loud else [0., 1.]])]

    audio = np.zeros(16000 * 8, np.float32)
    rng = np.random.default_rng(0)
    audio[:16000 * 3] = rng.normal(0, .3, 16000 * 3) * np.sin(np.arange(16000 * 3) / 7)
    words = [Word(t, s, s + .4) for t, s in zip("one two three four. five six seven eight.".split(),
                                                (0., .6, 1.2, 1.8, 4., 4.6, 5.2, 5.8))]
    labelled, report = label_speakers(words, audio, Session())
    assert [w.speaker_id for w in labelled] == ['voice-1'] * 4 + ['voice-2'] * 4 and report['status'] == 'labelled'
    assert [(w.text, w.start) for w in labelled] == [(w.text, w.start) for w in words]
    # No punctuation between the speakers: the turn alone splits the block.
    labelled = [Word(w.text.rstrip('.'), w.start, w.end, speaker_id=w.speaker_id) for w in labelled]
    blocks = chunk_clause_char_blocks(labelled, min_chars=9, max_chars=60)
    assert [{w.speaker_id for w in c.words} for c in blocks] == [{'voice-1'}, {'voice-2'}]


def test_unknown_speech_is_not_filled_across_a_long_silence(monkeypatch):
    import magic_hour_subtitles._2_speech.speaker_voices as voices
    vectors = iter([np.array([1., 0.]), np.array([0., 1.]), np.array([1., 0.])])
    monkeypatch.setattr(voices, 'embed', lambda *args: next(vectors))
    words = [Word('before', 0., 2.), Word('unknown', 20., 20.2), Word('after', 40., 42.)]
    labelled, _ = voices.label_speakers(words, np.ones(43 * voices.SAMPLE_RATE), None)
    assert [w.speaker_id for w in labelled] == ['voice-1', None, 'voice-1']


def test_short_speech_with_two_equally_similar_voices_is_unknown(monkeypatch):
    import magic_hour_subtitles._2_speech.speaker_voices as voices
    vectors = iter([np.array([1., 0.]), np.array([0., 1.]), np.array([.71, .70])])
    monkeypatch.setattr(voices, 'embed', lambda *args: next(vectors))
    words = [Word('one', 0., 2.), Word('two', 3., 5.), Word('uncertain', 6., 6.2)]
    labelled, _ = voices.label_speakers(words, np.ones(7 * voices.SAMPLE_RATE), None)
    assert labelled[-1].speaker_id is None


def test_supplied_speaker_labels_are_never_replaced(monkeypatch):
    import magic_hour_subtitles._2_speech.speaker_voices as voices
    monkeypatch.setattr(voices, 'embed', lambda *args: np.array([1., 0.]))
    words = [Word('known', 0., 2., speaker_id='host'), Word('unknown', 3., 5.)]
    labelled, _ = voices.label_speakers(words, np.ones(6 * voices.SAMPLE_RATE), None)
    assert labelled[0] == words[0]


def test_invalid_voice_embeddings_are_rejected():
    import pytest
    from magic_hour_subtitles._2_speech.speaker_voices import cluster_voices
    for rows in (np.array([[np.nan, 0.]]), np.array([[0., 0.]]), np.ones(3)):
        with pytest.raises(ValueError, match='embedding'):
            cluster_voices(rows)


def test_cannot_link_survives_transitive_cluster_merges():
    from magic_hour_subtitles._2_speech.speaker_voices import cluster_voices
    vectors = np.array([[1., 0.], [.99, .01], [.98, .02]])
    labels = cluster_voices(vectors, cannot_link=frozenset({(0, 2)}))
    assert labels[0] == labels[1] and labels[0] != labels[2]


def test_temporal_bridge_cannot_erase_a_different_short_voice(monkeypatch):
    import magic_hour_subtitles._2_speech.speaker_voices as voices
    vectors = iter([np.array([1., 0.]), np.array([0., 1.]), np.array([1., 0.])])
    monkeypatch.setattr(voices, 'embed', lambda *args: next(vectors))
    # Boundaries are caused by the 4 s cap; the unknown burst is adjacent.
    monkeypatch.setattr(voices, 'speech_segments', lambda words: [(0, 1), (1, 2), (2, 3)])
    words = [Word('before', 0., 2.), Word('different', 2.1, 2.3), Word('after', 2.4, 4.4)]
    labelled, _ = voices.label_speakers(words, np.ones(5 * voices.SAMPLE_RATE), None)
    assert [w.speaker_id for w in labelled] == ['voice-1', None, 'voice-1']


def test_truncated_audio_does_not_fabricate_a_long_speaker(monkeypatch):
    import magic_hour_subtitles._2_speech.speaker_voices as voices
    monkeypatch.setattr(voices, 'embed', lambda *args: np.array([1., 0.]))
    words = [Word('truncated', 0., 5.)]
    labelled, report = voices.label_speakers(words, np.ones(voices.SAMPLE_RATE // 2), None)
    assert labelled == words and labelled[0].speaker_id is None
    assert report['clustered_segments'] == 0
