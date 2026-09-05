"""Offline local-video benchmark; media and debug outputs stay outside Git."""
import argparse
import json
import re
import time
from pathlib import Path

from magic_hour_subtitles.content_classification import GenreFusion, VideoGenre, genre_to_content_category
from magic_hour_subtitles.ffmpeg import get_video_info
from magic_hour_subtitles.semantic_genre import build_transcript_classifier
from magic_hour_subtitles.style_profiles import ContentCategory
from magic_hour_subtitles.transcript_normalizer import normalize_transcript_words
from magic_hour_subtitles.visual_genre import (
    LocalCLIPGenreModel, OpenCVFrameDecoder, SemanticVisualGenreClassifier,
    make_contact_sheet,
)
from magic_hour_subtitles.models import Word


def evaluate(manifest, debug_dir=None):
    manifest = Path(manifest)
    samples = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
    transcript_classifier = build_transcript_classifier("hybrid")
    model = LocalCLIPGenreModel()
    visual_classifier = SemanticVisualGenreClassifier(model)
    whisper = None
    results = []
    for sample in samples:
        path = Path(sample["video"])
        if not path.is_absolute():
            path = manifest.parent / path
        if not path.is_file():
            print(f"SKIP {sample['id']}: missing video")
            continue
        expected = VideoGenre(sample["expected_genre"])
        if genre_to_content_category(expected) is not ContentCategory(sample["expected_category"]):
            raise ValueError("Expected genre/category mismatch")
        try:
            video = get_video_info(path)
            if "transcript" in sample:
                text = sample["transcript"]
            else:
                # Explicit local_files_only also prevents ASR downloads in tooling.
                if whisper is None:
                    from faster_whisper import WhisperModel
                    whisper = WhisperModel("small.en", device="cpu", compute_type="int8", local_files_only=True)
                segments, _ = whisper.transcribe(str(path), language="en", word_timestamps=True)
                words = [Word(w.word.strip(), w.start, w.end) for segment in segments for w in segment.words or ()]
                text = " ".join(w.text for w in normalize_transcript_words(words))
            started = time.perf_counter()
            transcript = transcript_classifier.classify(text)
            extraction_started = time.perf_counter()
            frames = OpenCVFrameDecoder().decode(path, video.duration)
            extraction_seconds = time.perf_counter() - extraction_started
            visual_started = time.perf_counter()
            visual = visual_classifier.classify(frames)
            visual_seconds = time.perf_counter() - visual_started
            fused = GenreFusion().fuse(transcript, visual)
            overhead = time.perf_counter() - started
            warm_started = time.perf_counter()
            visual_classifier.classify(frames)
            warm_seconds = time.perf_counter() - warm_started if model.model is not None else None
            if debug_dir:
                folder = Path(debug_dir) / re.sub(r"[^a-zA-Z0-9_-]", "_", sample["id"])
                folder.mkdir(parents=True, exist_ok=True)
                make_contact_sheet(frames).save(folder / "contact-sheet.jpg")
                for index, frame in enumerate(frames):
                    frame.image.save(folder / f"{index}-{frame.timestamp:.3f}.jpg")
            row = {
                "id": sample["id"], "expected_genre": expected.value,
                "expected_category": sample["expected_category"],
                "extraction_seconds": extraction_seconds, "visual_attempt_seconds": visual_seconds,
                "model_load_seconds": model.load_seconds, "warm_inference_seconds": warm_seconds,
                "classification_seconds_excluding_asr": overhead,
            }
            for name, prediction in (("transcript", GenreFusion().fuse(transcript, None)),
                                     ("visual", GenreFusion().fuse(None, visual)), ("fused", fused)):
                row[name] = {"genre": prediction.genre.value, "category": prediction.category.value,
                             "score": prediction.confidence, "evidence": prediction.evidence}
            print(json.dumps(row))
            results.append(row)
        except Exception as exc:
            print(f"SKIP {sample['id']}: {type(exc).__name__}: {exc}")
    for mode in ("transcript", "visual", "fused"):
        if results:
            print(mode, {"n": len(results),
                "genre_accuracy": sum(r[mode]["genre"] == r["expected_genre"] for r in results) / len(results),
                "category_accuracy": sum(r[mode]["category"] == r["expected_category"] for r in results) / len(results),
                "unknown_rate": sum(r[mode]["genre"] == "unknown" for r in results) / len(results)})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="benchmarks/visual_classification_manifest.json")
    parser.add_argument("--debug-dir", type=Path)
    args = parser.parse_args()
    evaluate(args.manifest, args.debug_dir)
