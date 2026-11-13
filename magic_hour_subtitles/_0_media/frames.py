"""OpenCV frame decoding that shows a video the way players and the export do."""

from __future__ import annotations

from pathlib import Path


def open_video_capture(video_path: str | Path):
    """``cv2.VideoCapture`` whose frames are upright for sources with a rotation tag.

    Phones store portrait video sideways with a rotation tag. FFmpeg applies
    it when exporting; this OpenCV build does not unless asked, so analysis
    would otherwise see a sideways picture of a different shape than the output.
    """
    import cv2
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture
