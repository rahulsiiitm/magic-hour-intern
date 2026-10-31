"""Offline real-video benchmark; media and debug outputs stay outside Git."""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from magic_hour_subtitles._1_understanding.content_classification import GenreFusion, VideoGenre, genre_to_content_category
from magic_hour_subtitles._0_media.ffmpeg import get_video_info
from magic_hour_subtitles._1_understanding.semantic_genre import build_transcript_classifier
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory
from magic_hour_subtitles._2_speech.transcript_normalizer import normalize_transcript_words
from magic_hour_subtitles._1_understanding.visual_genre import (
    CategoryVisualGenreClassifier,
    LocalCLIPCategoryModel,
    OpenCVFrameDecoder,
    make_contact_sheet,
)
from magic_hour_subtitles.core.models import Word


MODES = ("transcript", "visual", "fused")
SPLITS = ("dev", "holdout", "final-holdout")
ANALYSIS_SPLITS = ("dev", "holdout")
LABEL_CONFIDENCE_VALUES = ("clear", "moderate", "ambiguous")
SPEECH_AVAILABILITY_VALUES = ("normal", "sparse", "none")
ORIENTATION_VALUES = ("landscape", "portrait", "square")
BOUNDARY_TAG_VALUES = (
    "podcast-vs-talking-head",
    "tutorial-vs-product-tech",
    "sports-vs-educational",
    "cinematic-vs-social",
    "gameplay-vs-commentary",
)


def _video_path(manifest_path, raw_path):
    path = Path(raw_path)
    return path if path.is_absolute() else Path(manifest_path).parent / path


def _file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path):
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_samples = payload.get("samples")
    if not isinstance(raw_samples, list):
        raise ValueError("visual benchmark manifest must contain a samples list")
    seen = set()
    seen_paths = {}
    existing_by_size = {}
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
        split = raw.get("split")
        if split not in SPLITS:
            raise ValueError(f"split must be dev, holdout, or final-holdout for {sample_id}")
        label_confidence = raw.get("label_confidence")
        if label_confidence not in LABEL_CONFIDENCE_VALUES:
            raise ValueError(f"invalid label_confidence for {sample_id}")
        speech_availability = raw.get("speech_availability")
        if speech_availability is not None and speech_availability not in SPEECH_AVAILABILITY_VALUES:
            raise ValueError(f"invalid speech_availability for {sample_id}")
        orientation = raw.get("orientation")
        if orientation is not None and orientation not in ORIENTATION_VALUES:
            raise ValueError(f"invalid orientation for {sample_id}")
        boundary_tags = raw.get("boundary_tags", ())
        if not isinstance(boundary_tags, (list, tuple)) or any(
            not isinstance(tag, str) or not tag.strip() for tag in boundary_tags
        ):
            raise ValueError(f"invalid boundary_tags for {sample_id}")
        if len(boundary_tags) != len(set(boundary_tags)):
            raise ValueError(f"duplicate boundary_tags for {sample_id}")
        resolved_path = _video_path(path, raw["video"]).resolve(strict=False)
        path_key = str(resolved_path).casefold()
        if path_key in seen_paths:
            raise ValueError(f"duplicate video path for {seen_paths[path_key]} and {sample_id}")
        seen_paths[path_key] = sample_id
        if resolved_path.is_file():
            existing_by_size.setdefault(resolved_path.stat().st_size, []).append((sample_id, resolved_path))
        seen.add(sample_id)
        samples.append({**raw, "id": sample_id, "expected_genres": genres,
                        "expected_category_value": category, "split": split,
                        "label_confidence": label_confidence})

    for same_size in existing_by_size.values():
        if len(same_size) < 2:
            continue
        digests = {}
        for sample_id, video_path in same_size:
            digest = _file_digest(video_path)
            if digest in digests:
                raise ValueError(f"duplicate video content for {digests[digest]} and {sample_id}")
            digests[digest] = sample_id
    return tuple(samples)


def coverage_statistics(samples):
    result = {}
    scopes = {
        "dev": ("development", lambda sample: sample["split"] == "dev"),
        "holdout": ("historical-holdout", lambda sample: sample["split"] == "holdout"),
        "final-holdout": ("sealed-final-holdout", lambda sample: sample["split"] == "final-holdout"),
        "analysis": ("development-plus-historical-holdout", lambda sample: sample["split"] in ANALYSIS_SPLITS),
        "all": ("full-manifest", lambda _sample: True),
    }
    for split, (role, predicate) in scopes.items():
        selected = [sample for sample in samples if predicate(sample)]
        categories = {}
        genres = set()
        confidence = {value: 0 for value in LABEL_CONFIDENCE_VALUES}
        speech = {value: 0 for value in SPEECH_AVAILABILITY_VALUES}
        speech["unspecified"] = 0
        orientations = {value: 0 for value in ORIENTATION_VALUES}
        orientations["unspecified"] = 0
        boundary_tags = {value: 0 for value in BOUNDARY_TAG_VALUES}
        untagged = 0
        for sample in selected:
            category = sample["expected_category_value"].value
            categories[category] = categories.get(category, 0) + 1
            genres.update(genre.value for genre in sample["expected_genres"])
            confidence[sample["label_confidence"]] += 1
            speech[sample.get("speech_availability", "unspecified")] += 1
            orientations[sample.get("orientation", "unspecified")] += 1
            tags = sample.get("boundary_tags", ())
            if not tags:
                untagged += 1
            for tag in tags:
                boundary_tags[tag] = boundary_tags.get(tag, 0) + 1
        category_counts = {
            category.value: categories.get(category.value, 0)
            for category in ContentCategory
        }
        result[split] = {
            "role": role,
            "total": len(selected),
            "categories": category_counts,
            "genres": sorted(genres),
            "label_confidence": confidence,
            "speech_availability": speech,
            "orientation": orientations,
            "boundary_tags": dict(sorted(boundary_tags.items())),
            "untagged_count": untagged,
            "missing_categories": [category for category, count in category_counts.items() if count == 0],
            "underrepresented_categories": [category for category, count in category_counts.items() if count < 2],
        }
    return result


def select_evaluation_samples(samples, split="all", *, include_final_holdout=False):
    """Select inference inputs while keeping the sealed split opt-in."""
    if split not in (*SPLITS, "all"):
        raise ValueError(f"invalid evaluation split: {split}")
    if split == "final-holdout":
        if not include_final_holdout:
            raise ValueError("final-holdout inference requires include_final_holdout=True")
        return tuple(sample for sample in samples if sample["split"] == "final-holdout")
    if include_final_holdout and split != "all":
        raise ValueError("include_final_holdout may only be combined with split='all' or split='final-holdout'")
    allowed = set(ANALYSIS_SPLITS)
    if include_final_holdout:
        allowed.add("final-holdout")
    if split == "all":
        return tuple(sample for sample in samples if sample["split"] in allowed)
    return tuple(sample for sample in samples if sample["split"] == split)


def transcribe_video(whisper, path):
    """Return benchmark transcript text; silent/undecodable audio stays visual-only."""
    try:
        segments, _ = whisper.transcribe(str(path), language="en", word_timestamps=True)
        words = [Word(w.word.strip(), w.start, w.end) for segment in segments for w in segment.words or ()]
        return " ".join(w.text for w in normalize_transcript_words(words)), None
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"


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


def analyze_by_split(rows):
    return {name: analyze_results([row for row in rows if row["split"] == name]) for name in SPLITS}


def evaluate(
    manifest, debug_dir=None, split="all", *, quiet=False, return_skipped=False,
    include_final_holdout=False,
):
    manifest = Path(manifest)
    manifest_samples = load_manifest(manifest)
    samples = select_evaluation_samples(
        manifest_samples, split, include_final_holdout=include_final_holdout,
    )
    transcript_classifier = build_transcript_classifier("hybrid")
    model = LocalCLIPCategoryModel()
    visual_classifier = CategoryVisualGenreClassifier(model)
    whisper = None
    results = []
    skipped = []

    def emit(message):
        if not quiet:
            print(message)

    for sample in samples:
        path = _video_path(manifest, sample["video"])
        if not path.is_file():
            reason = "missing video"
            skipped.append({"id": sample["id"], "video": str(sample["video"]), "reason": reason})
            emit(f"SKIP {sample['id']}: {reason}")
            continue
        try:
            video = get_video_info(path)
            if "transcript" in sample:
                text = sample["transcript"]
                transcript_error = None
            else:
                if whisper is None:
                    from faster_whisper import WhisperModel
                    whisper = WhisperModel("small.en", device="cpu", compute_type="int8", local_files_only=True)
                text, transcript_error = transcribe_video(whisper, path)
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
                "id": sample["id"], "video": str(sample["video"]),
                "expected_genres": [genre.value for genre in sample["expected_genres"]],
                "expected_category": sample["expected_category_value"].value,
                "notes": sample.get("notes", ""), "split": sample["split"],
                "label_confidence": sample["label_confidence"],
                "transcript_error": transcript_error,
                "extraction_seconds": extraction_seconds,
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
            row["visual_error"] = next(
                (item for item in visual.evidence
                 if item.startswith(("visual:unavailable", "visual:decode failed"))),
                None,
            )
            emit(json.dumps(row))
            results.append(row)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            skipped.append({"id": sample["id"], "video": str(sample["video"]), "reason": reason})
            emit(f"SKIP {sample['id']}: {reason}")
    emit("COVERAGE " + json.dumps(coverage_statistics(manifest_samples), sort_keys=True))
    emit("SUMMARY " + json.dumps(analyze_results(results), sort_keys=True))
    if split == "all":
        for name, summary in analyze_by_split(results).items():
            emit(f"{name.upper()}_SUMMARY " + json.dumps(summary, sort_keys=True))
    return (results, skipped) if return_skipped else results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="benchmarks/manifests/visual/classification.json")
    parser.add_argument("--debug-dir", type=Path)
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument(
        "--include-final-holdout", action="store_true",
        help="explicitly authorize inference on sealed final-holdout samples",
    )
    parser.add_argument(
        "--coverage-only", action="store_true",
        help="inspect all manifest coverage, including final-holdout, without inference",
    )
    args = parser.parse_args()
    if args.coverage_only:
        print("MANIFEST_COVERAGE " + json.dumps(
            coverage_statistics(load_manifest(args.manifest)), sort_keys=True,
        ))
    else:
        if args.include_final_holdout:
            print("FINAL-HOLDOUT INFERENCE EXPLICITLY REQUESTED")
        evaluate(
            args.manifest, args.debug_dir, args.split,
            include_final_holdout=args.include_final_holdout,
        )
