"""Magic Hour Dynamic Subtitles - TikTok-style subtitle generator for video."""

__version__ = "0.1.0"

import sys
from . import _0_media, _1_understanding, _2_speech
from ._0_media import compositor, ffmpeg

# Backward-compatible module aliases in sys.modules so callers and test mocks
# targeting 'src.ffmpeg', 'src.compositor', 'src.understanding', 'src.speech' resolve cleanly.
sys.modules["src.ffmpeg"] = ffmpeg
sys.modules["src.compositor"] = compositor

sys.modules["src.understanding"] = _1_understanding
sys.modules["src.understanding.content_classification"] = _1_understanding.content_classification
sys.modules["src.understanding.content_profile"] = _1_understanding.content_profile
sys.modules["src.understanding.semantic_genre"] = _1_understanding.semantic_genre
sys.modules["src.understanding.visual_genre"] = _1_understanding.visual_genre

sys.modules["src.speech"] = _2_speech
sys.modules["src.speech.alignment"] = _2_speech.alignment
sys.modules["src.speech.transcription"] = _2_speech.transcription
sys.modules["src.speech.prosody"] = _2_speech.prosody
sys.modules["src.speech.prominence"] = _2_speech.prominence
