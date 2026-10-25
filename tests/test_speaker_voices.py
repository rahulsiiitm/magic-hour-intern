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
