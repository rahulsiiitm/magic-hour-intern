"""Layer 0 Media I/O: FFmpeg wrapper, probing, audio demuxing, and video compositing."""

from .ffmpeg import (
    extract_audio,
    get_ffmpeg_exe,
    get_ffmpeg_version,
    get_media_duration,
    get_video_info,
    run_ffmpeg,
)
from .compositor import (
    compose,
    normalise_timeline,
    restore_foreground_pixels,
)

__all__ = [
    "extract_audio",
    "get_ffmpeg_exe",
    "get_ffmpeg_version",
    "get_media_duration",
    "get_video_info",
    "run_ffmpeg",
    "compose",
    "normalise_timeline",
    "restore_foreground_pixels",
]
