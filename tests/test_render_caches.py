"""Speech and person-matte caches: a restyle reuses work without changing a single output."""

import numpy as np
import pytest

from magic_hour_subtitles._1_understanding import person_matte
from magic_hour_subtitles._2_speech import speech_cache
from magic_hour_subtitles._2_speech.canonical_speech import CanonicalSpeechPlan, CanonicalWord, SpeechProvenance
from magic_hour_subtitles.core.models import cache_directory


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MAGIC_HOUR_CACHE", "on")
    monkeypatch.setenv("MAGIC_HOUR_CACHE_DIR", str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_caching_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MAGIC_HOUR_CACHE", "off")
    assert cache_directory("speech_plans") is None
    monkeypatch.setenv("MAGIC_HOUR_CACHE", "on")
    monkeypatch.setenv("MAGIC_HOUR_CACHE_DIR", str(tmp_path))
    assert cache_directory("speech_plans") == tmp_path / "speech_plans"


def _plan(primary_device="cuda"):
    words = (CanonicalWord(0, "Hello", 0.1, 0.4, .9, 0.1, 0.4, 0.12, 0.38, .8, "wav2vec2"),
             CanonicalWord(1, "there.", 0.5, 0.9, .8, 0.5, 0.9, None, None, None, "asr", "speaker_1"))
    provenance = SpeechProvenance(
        "faster-whisper", "1.0", "large-v3-turbo", "cuda", "float16", "small", "large-v3-turbo", primary_device,
        "float16", "en", True, "abc", False, None, True, "wav2vec2", "rev", "en", "aligned",
        (("punctuation", "1"),), primary_model="large-v3-turbo", primary_device=primary_device,
        recovery_windows=((0.0, 0.3),), transcription_segments=((0.0, 0.9, -.2, .01, False),),
        speech_without_words=((2.0, 3.5),))
    return CanonicalSpeechPlan("canonical-speech.v1", "en", words, provenance)


def test_a_speech_plan_round_trips_exactly(cache):
    plan = _plan()
    assert speech_cache.save_speech_plan("k", plan) is not None
    assert speech_cache.load_speech_plan("k") == plan
    assert speech_cache.load_speech_plan("other") is None


def test_a_fallback_run_and_an_unreadable_entry_are_never_served(cache):
    assert speech_cache.save_speech_plan("k", _plan(primary_device="cpu")) is None
    (cache / "speech_plans").mkdir(parents=True)
    broken = cache / "speech_plans" / "bad.json"
    broken.write_text("{not json")
    assert speech_cache.load_speech_plan("bad") is None and not broken.exists()


def test_the_speech_key_changes_with_the_video_settings_and_transcript(tmp_path):
    video, other, script = tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "script.txt"
    video.write_bytes(b"a")
    other.write_bytes(b"b")
    script.write_text("one")
    base = speech_cache.speech_cache_key(video, {"language": "en", "transcript_path": script})
    assert base == speech_cache.speech_cache_key(video, {"language": "en", "transcript_path": script})
    assert base != speech_cache.speech_cache_key(other, {"language": "en", "transcript_path": script})
    assert base != speech_cache.speech_cache_key(video, {"language": "auto", "transcript_path": script})
    script.write_text("two")
    assert base != speech_cache.speech_cache_key(video, {"language": "en", "transcript_path": script})


class _FakeMatte:
    """Stateful like the real matte: each mask depends on every earlier request."""

    built = 0

    def __init__(self):
        type(self).built += 1
        self.requests = []

    def mask_at(self, timestamp):
        self.requests.append(timestamp)
        if timestamp >= 9:
            return None
        value = int(sum(self.requests) * 37) % 256
        return np.full((4, 6), value, np.uint8)

    def close(self):
        pass


def _cached(folder):
    return person_matte.CachedPersonMatte(folder, "key", _FakeMatte, output_width=6, output_height=4,
                                          backend="sam2", scene_cuts=[2.])


def _run(provider, times):
    masks = [provider.mask_at(t) for t in times]
    provider.close()
    return masks


def _same(a, b):
    return all((x is None and y is None) or (x is not None and y is not None and np.array_equal(x, y))
               for x, y in zip(a, b, strict=True))


def test_a_repeated_run_is_served_without_computing(tmp_path):
    times = [0., .5, 1., 9.]
    _FakeMatte.built = 0
    first = _run(_cached(tmp_path), times)
    assert _FakeMatte.built == 1 and len(list(tmp_path.glob("*.npz"))) == 1
    second = _cached(tmp_path)
    again = _run(second, times)
    assert _FakeMatte.built == 1 and not second.computed
    assert _same(first, again) and again[-1] is None


def test_a_different_run_rebuilds_tracking_and_matches_an_uncached_run(tmp_path):
    _run(_cached(tmp_path), [0., .5, 1.])
    changed = [0., .5, 1.5, 2.5]
    uncached = _FakeMatte()
    expected = [uncached.mask_at(t) for t in changed]
    provider = _cached(tmp_path)
    assert _same(_run(provider, changed), expected) and provider.computed
    assert len(list(tmp_path.glob("*.npz"))) == 2  # Both request sequences stay available.


def test_scene_cuts_are_answered_without_a_model(tmp_path):
    _FakeMatte.built = 0
    provider = _cached(tmp_path)
    assert provider.scene_cut_between(1., 3.) and not provider.scene_cut_between(2.5, 3.)
    assert _FakeMatte.built == 0


def test_pruning_removes_whole_entries_oldest_first_and_spares_the_kept_one(tmp_path):
    import os
    from magic_hour_subtitles.core.models import prune_cache_folder
    for i, name in enumerate(("old", "mid", "new", "kept")):
        for suffix in (".npz", ".json"):
            path = tmp_path / f"{name}{suffix}"
            path.write_bytes(b"x" * 500)
            os.utime(path, (i if name != "kept" else -1,) * 2)  # "kept" is the oldest.
    (tmp_path / ".writing.npz").write_bytes(b"x" * 5000)  # Another worker's temporary.
    assert prune_cache_folder(tmp_path, 2000, keep="kept") == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        ".writing.npz", "kept.json", "kept.npz", "new.json", "new.npz"]


def test_pruning_skips_files_that_vanish_or_cannot_be_deleted(tmp_path, monkeypatch):
    from pathlib import Path
    from magic_hour_subtitles.core.models import prune_cache_folder
    for name in ("a", "b"):
        (tmp_path / f"{name}.npz").write_bytes(b"x" * 100)
    real_unlink = Path.unlink

    def locked(self, missing_ok=False):
        if self.name == "a.npz":
            raise PermissionError("held open by another worker")
        return real_unlink(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", locked)
    prune_cache_folder(tmp_path, 0)  # Must not raise.
    assert [p.name for p in tmp_path.iterdir()] == ["a.npz"]


def test_a_matte_cache_that_cannot_be_stored_never_fails_the_render(tmp_path, monkeypatch, caplog):
    times = [0., .5]
    provider = _cached(tmp_path)
    masks = [provider.mask_at(t) for t in times]
    monkeypatch.setattr(np, "savez", lambda *a, **k: (_ for _ in ()).throw(OSError("No space left on device")))
    provider.close()  # Must not raise.
    assert "not stored" in caplog.text and not list(tmp_path.glob("*.npz")) and not list(tmp_path.glob(".*"))
    assert all(m is not None for m in masks)


def test_a_damaged_matte_entry_falls_back_to_the_live_matte(tmp_path):
    times = [0., .5, 1.]
    expected = _run(_cached(tmp_path), times)
    [entry] = tmp_path.glob("*.npz")
    data = dict(np.load(entry))
    del data["m1"]  # The second mask is missing from the stored entry.
    np.savez(entry, **data)
    provider = _cached(tmp_path)
    assert _same(_run(provider, times), expected) and provider.computed


def test_a_speech_plan_that_cannot_be_written_is_only_logged(cache, monkeypatch, caplog):
    import tempfile
    monkeypatch.setattr(tempfile, "mkstemp", lambda **k: (_ for _ in ()).throw(OSError("read-only")))
    assert speech_cache.save_speech_plan("k", _plan()) is None
    assert "Speech cache not stored" in caplog.text


def test_the_frame_analysis_cache_follows_the_shared_cache_settings(tmp_path, monkeypatch):
    from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisCache
    monkeypatch.delenv("MAGIC_HOUR_VISION_CACHE_DIR", raising=False)
    monkeypatch.setenv("MAGIC_HOUR_CACHE", "on")
    monkeypatch.setenv("MAGIC_HOUR_CACHE_DIR", str(tmp_path))
    assert AnalysisCache().root == tmp_path / "vision_analyses" and AnalysisCache().enabled
    monkeypatch.setenv("MAGIC_HOUR_VISION_CACHE_DIR", str(tmp_path / "own"))
    assert AnalysisCache().root == tmp_path / "own"
    monkeypatch.setenv("MAGIC_HOUR_CACHE", "off")
    assert not AnalysisCache().enabled
    assert AnalysisCache(tmp_path / "explicit").enabled  # An explicit folder is a deliberate choice.


def test_the_provider_uses_the_live_matte_when_caching_is_off(monkeypatch, tmp_path):
    monkeypatch.setattr(person_matte, "DensePersonMatte", lambda *a, **k: ("live", k["backend"]))
    assert person_matte.person_matte_provider(tmp_path / "v.mp4", output_width=4, output_height=4,
                                              backend="yolo") == ("live", "yolo")


def test_a_locked_unreadable_speech_entry_and_a_malformed_size_never_fail_the_render(cache, monkeypatch, caplog):
    from pathlib import Path
    (cache / "speech_plans").mkdir(parents=True)
    (cache / "speech_plans" / "bad.json").write_text("{not json")
    monkeypatch.setattr(Path, "unlink", lambda self, missing_ok=False: (_ for _ in ()).throw(PermissionError("in use")))
    assert speech_cache.load_speech_plan("bad") is None  # Held open by another worker: a miss, not an error.
    monkeypatch.undo()
    monkeypatch.setenv("MAGIC_HOUR_CACHE", "on")
    monkeypatch.setenv("MAGIC_HOUR_CACHE_DIR", str(cache))
    monkeypatch.setenv("MAGIC_HOUR_SPEECH_CACHE_MB", "plenty")
    assert speech_cache.save_speech_plan("k", _plan()) is None
    assert "Speech cache not stored" in caplog.text
