"""Bounded visual evidence and optional, strictly local CLIP classification."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Protocol, Sequence

from PIL import Image, ImageOps

from .content_classification import (
    GenreCandidate, GenrePrediction, RepresentativeFrame, VideoGenre,
    sample_frame_timestamps,
)


class FrameDecoder(Protocol):
    def decode(self, path: str | Path, duration: float) -> tuple[RepresentativeFrame, ...]: ...


class OpenCVFrameDecoder:
    """Seek to at most five positions; never walk the entire video."""

    def decode(self, path: str | Path, duration: float) -> tuple[RepresentativeFrame, ...]:
        import cv2

        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise OSError("Cannot open video for classification")
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or count <= 0:
                raise ValueError("Invalid video frame metadata")
            frames = []
            seen = set()
            for timestamp in sample_frame_timestamps(duration, 5):
                # Stay away from partially indexed opening/closing GOPs.
                timestamp = duration * .05 + timestamp * .90
                index = min(count - 1, max(0, int(timestamp * fps)))
                if index in seen:
                    continue
                seen.add(index)
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, pixels = capture.read()
                if not ok:
                    raise OSError(f"Cannot decode classification frame {index}")
                image = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
                image.thumbnail((512, 512))
                frames.append(RepresentativeFrame(index / fps, image))
            return tuple(frames)
        finally:
            capture.release()


def make_contact_sheet(frames: Sequence[RepresentativeFrame]) -> Image.Image:
    if not frames or len(frames) > 5:
        raise ValueError("Contact sheet requires 1–5 frames")
    sheet = Image.new("RGB", (3 * 256, ((len(frames) + 2) // 3) * 256), "#181818")
    for index, frame in enumerate(frames):
        if not isinstance(frame.image, Image.Image):
            raise ValueError("Frame must contain a Pillow image")
        tile = ImageOps.contain(frame.image.convert("RGB"), (256, 256))
        sheet.paste(tile, (index % 3 * 256 + (256 - tile.width) // 2,
                           index // 3 * 256 + (256 - tile.height) // 2))
    return sheet


VISUAL_DESCRIPTIONS = dict(zip(
    (genre for genre in VideoGenre if genre is not VideoGenre.UNKNOWN),
    (
        "people talking in a podcast studio with microphones",
        "an interviewer and guest sitting opposite each other",
        "a presenter speaking directly to the camera",
        "a person telling a personal story to the camera",
        "a presenter explaining with supporting graphics",
        "hands demonstrating successive instructional steps",
        "educational diagrams and explanatory illustrations",
        "a lecturer teaching beside a board or projected slides",
        "hands or screen recordings showing how to complete a task",
        "a person handling and evaluating a consumer product in close-up",
        "hands opening product packaging and removing accessories",
        "devices, computer interfaces and hardware being demonstrated",
        "polished close-up product shots highlighting design",
        "two products presented side by side for comparison",
        "people performing humorous situations and exaggerated reactions",
        "internet meme images with reaction text overlays",
        "people attempting an entertainment challenge or contest",
        "actors performing a short social comedy scene",
        "video game footage with characters and HUD elements",
        "video game footage with a streamer face camera and chat overlay",
        "athletes competing on a sports field or court with scoreboards",
        "sports presenters analyzing match footage and tactics",
        "people exercising and demonstrating workout movements",
        "cinematic scenery, composed B-roll and atmospheric landscapes",
        "cinematic fictional scenes with actors or animated characters",
        "travel footage of villages, landscapes and people on a journey",
        "documentary footage of real people, historical archives and places",
    ),
))


class VisualSemanticModel(Protocol):
    def classify(self, frames: Sequence[RepresentativeFrame]) -> tuple[GenreCandidate, ...]: ...


class LocalCLIPGenreModel:
    """CPU CLIP adapter. Every loader is hard-coded to local_files_only=True."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.model_name = model_name
        self.model = None
        self.processor = None
        self.load_seconds = None
        self.inference_seconds = None

    def classify(self, frames):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if self.model is None:
            started = time.perf_counter()
            self.processor = CLIPProcessor.from_pretrained(self.model_name, local_files_only=True)
            self.model = CLIPModel.from_pretrained(self.model_name, local_files_only=True).cpu().eval()
            self.load_seconds = time.perf_counter() - started
        started = time.perf_counter()
        # Individual images retain more detail than shrinking a contact sheet.
        inputs = self.processor(
            text=[f"A video frame showing {text}." for text in VISUAL_DESCRIPTIONS.values()],
            images=[frame.image for frame in frames], return_tensors="pt", padding=True,
        )
        with torch.inference_mode():
            output = self.model(**inputs)
            similarities = output.image_embeds @ output.text_embeds.T
            scores = similarities.mean(dim=0).tolist()
        self.inference_seconds = time.perf_counter() - started
        return tuple(GenreCandidate(genre, max(0., min(1., (score + 1.) / 2.)))
                     for genre, score in zip(VISUAL_DESCRIPTIONS, scores))


class SemanticVisualGenreClassifier:
    def __init__(self, model: VisualSemanticModel | None = None):
        self.model = model if model is not None else LocalCLIPGenreModel()

    def classify(self, frames):
        if not frames:
            return GenrePrediction(VideoGenre.UNKNOWN, 0., ("visual:no frames",))
        try:
            if len(frames) > 5 or any(not isinstance(f.image, Image.Image) for f in frames):
                raise ValueError("Expected at most five decoded Pillow frames")
            candidates = tuple(self.model.classify(frames))
            if not candidates or any(not isinstance(c, GenreCandidate) or c.genre not in VISUAL_DESCRIPTIONS for c in candidates):
                raise ValueError("Invalid visual candidates")
            if len({c.genre for c in candidates}) != len(candidates):
                raise ValueError("Duplicate visual candidates")
            ranked = tuple(sorted(candidates, key=lambda c: (-c.score, c.genre.value)))
            top = ranked[0]
            margin = top.score - ranked[1].score if len(ranked) > 1 else top.score
            evidence = (f"visual:{type(self.model).__name__}", f"visual:frames={len(frames)}", f"visual:margin={margin:.3f}")
            # Initial uncalibrated similarity gates; require evaluation before tuning.
            if top.score < .60 or margin < .005:
                return GenrePrediction(VideoGenre.UNKNOWN, min(top.score, .59), (*evidence, "visual:weak or ambiguous"), ranked[:3])
            return GenrePrediction(top.genre, top.score, evidence, ranked[:3])
        except Exception as exc:
            return GenrePrediction(VideoGenre.UNKNOWN, 0., (f"visual:unavailable ({type(exc).__name__}: {str(exc)[:160]})",))


def classify_video_visual(path, duration, *, decoder=None, classifier=None):
    """Failure boundary shared by pipeline and video evaluation."""
    try:
        frames = (decoder or OpenCVFrameDecoder()).decode(path, duration)
    except Exception as exc:
        return GenrePrediction(VideoGenre.UNKNOWN, 0., (f"visual:decode failed ({type(exc).__name__})",))
    return (classifier or SemanticVisualGenreClassifier()).classify(frames)
