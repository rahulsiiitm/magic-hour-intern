"""Offline real-video benchmark; media and debug outputs stay outside Git."""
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
from magic_hour_subtitles.visual_genre import LocalCLIPGenreModel, OpenCVFrameDecoder, SemanticVisualGenreClassifier, make_contact_sheet
from magic_hour_subtitles.models import Word


MODES = ("transcript", "visual", "fused")


def load_manifest(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_samples = payload.get("samples")
    if not isinstance(raw_samples, list):
        raise ValueError("visual benchmark manifest must contain a samples list")
    seen = set()
    samples = []
    for raw in raw_samples:
        sample_id = str(raw.get("id", ""))
        if not sample_id or sample_id in seen:
            raise ValueError("visual benchmark ids must be non-empty and unique")
        raw_genres = raw.get("expected_genres")
        if raw_genres is None:
            raw_genres = [raw["expected_genre"]]
        if not isinstance(raw_genres, list) or not raw_genres:
            raise ValueError(f"expected_genres must be a non-empty list for {sample_id}")
        genres = tuple(VideoGenre(value) for value in raw_genres)
        category = ContentCategory(raw["expected_category"])
        if any(genre_to_content_category(genre) is not category for genre in genres):
            raise ValueError(f"expected genre/category mismatch for {sample_id}")
        seen.add(sample_id)
        samples.append({**raw, "id": sample_id, "expected_genres": genres,
                        "expected_category_value": category})
    return tuple(samples)


def _score_summary(rows, mode, correct):
    scores = [row[mode]["score"] for row in rows
              if (row[mode]["category"] == row["expected_category"]) is correct]
    if not scores:
        return {"count": 0, "mean": None, "min": None, "max": None}
    return {"count": len(scores), "mean": sum(scores) / len(scores),
            "min": min(scores), "max": max(scores)}


def analyze_results(rows):
    summary = {"total": len(rows), "modes": {}, "confusions": [],
               "cross_category_disagreements": [], "same_category_genre_disagreements": [],
               "unknown_cases": []}
    for mode in MODES:
        per_category = {}
        for row in rows:
            bucket = per_category.setdefault(row["expected_category"], [0, 0])
            bucket[1] += 1
            bucket[0] += row[mode]["category"] == row["expected_category"]
            if row[mode]["category"] != row["expected_category"]:
                summary["confusions"].append({
                    "id": row["id"], "mode": mode,
                    "expected_category": row["expected_category"],
                    "predicted_genre": row[mode]["genre"],
                    "predicted_category": row[mode]["category"],
                })
            if row[mode]["genre"] == "unknown":
                summary["unknown_cases"].append({
                    "id": row["id"], "mode": mode,
                    "expected_category": row["expected_category"],
                    "evidence": row[mode]["evidence"],
                })
        total = len(rows)
        summary["modes"][mode] = {
            "genre_accuracy": (sum(row[mode]["genre"] in row["expected_genres"] for row in rows) / total if total else 0.0),
            "category_accuracy": (sum(row[mode]["category"] == row["expected_category"] for row in rows) / total if total else 0.0),
            "unknown_rate": (sum(row[mode]["genre"] == "unknown" for row in rows) / total if total else 0.0),
            "per_category_accuracy": {category: hits / count for category, (hits, count) in sorted(per_category.items())},
            "scores": {"correct": _score_summary(rows, mode, True),
                       "incorrect": _score_summary(rows, mode, False)},
        }

    for row in rows:
        transcript = row["transcript"]
        visual = row["visual"]
        if transcript["category"] == visual["category"]:
            if transcript["genre"] != visual["genre"]:
                summary["same_category_genre_disagreements"].append(row["id"])
            continue
        transcript_correct = transcript["category"] == row["expected_category"]
        visual_correct = visual["category"] == row["expected_category"]
        fused_correct = row["fused"]["category"] == row["expected_category"]
        summary["cross_category_disagreements"].append({
            "id": row["id"], "expected_category": row["expected_category"],
            "transcript": transcript, "visual": visual, "fused": row["fused"],
            "correct_signal": ("transcript" if transcript_correct and not visual_correct else
                               "visual" if visual_correct and not transcript_correct else
                               "both" if transcript_correct and visual_correct else "neither"),
            "fusion_correct": fused_correct,
        })
    disagreements = summary["cross_category_disagreements"]
    summary["disagreement_counts"] = {
        "total": len(disagreements),
        "transcript_wins": sum(item["correct_signal"] == "transcript" for item in disagreements),
        "visual_wins": sum(item["correct_signal"] == "visual" for item in disagreements),
        "both_wrong": sum(item["correct_signal"] == "neither" for item in disagreements),
        "fusion_correct": sum(item["fusion_correct"] for item in disagreements),
        "fusion_made_worse": sum(not item["fusion_correct"] and item["correct_signal"] in ("transcript", "visual") for item in disagreements),
    }
    return summary


def evaluate(manifest, debug_dir=None):
    manifest = Path(manifest)
    samples = load_manifest(manifest)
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
        try:
            video = get_video_info(path)
            if "transcript" in sample:
                text = sample["transcript"]
            else:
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
            if debug_dir:
                folder = Path(debug_dir) / re.sub(r"[^a-zA-Z0-9_-]", "_", sample["id"])
                folder.mkdir(parents=True, exist_ok=True)
                make_contact_sheet(frames).save(folder / "contact-sheet.jpg")
                for index, frame in enumerate(frames):
                    frame.image.save(folder / f"{index}-{frame.timestamp:.3f}.jpg")
            row = {
                "id": sample["id"], "expected_genres": [genre.value for genre in sample["expected_genres"]],
                "expected_category": sample["expected_category_value"].value,
                "notes": sample.get("notes", ""), "extraction_seconds": extraction_seconds,
                "visual_classification_seconds": visual_seconds,
                "classification_seconds_excluding_asr": overhead,
            }
            for name, prediction in (("transcript", GenreFusion().fuse(transcript, None)),
                                     ("visual", GenreFusion().fuse(None, visual)), ("fused", fused)):
                row[name] = {"genre": prediction.genre.value, "category": prediction.category.value,
                             "score": prediction.confidence, "evidence": prediction.evidence}
            row["transcript"]["candidates"] = [
                {"genre": candidate.genre.value, "score": candidate.score,
                 "category": genre_to_content_category(candidate.genre).value}
                for candidate in transcript.candidates
            ]
            row["visual"]["candidates"] = [
                {"genre": candidate.genre.value, "score": candidate.score,
                 "category": genre_to_content_category(candidate.genre).value}
                for candidate in visual.candidates
            ]
            print(json.dumps(row))
            results.append(row)
        except Exception as exc:
            print(f"SKIP {sample['id']}: {type(exc).__name__}: {exc}")
    print("SUMMARY", json.dumps(analyze_results(results), sort_keys=True))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="benchmarks/visual_classification_manifest.json")
    parser.add_argument("--debug-dir", type=Path)
    args = parser.parse_args()
    evaluate(args.manifest, args.debug_dir)
