"""Compatibility shim for caption_chunker (formerly at src/ root).

Canonical implementation now lives in `src._2_speech.caption_chunker`.
"""

from __future__ import annotations

import sys
import src._2_speech.caption_chunker as _canonical

sys.modules[__name__] = _canonical

from src._2_speech.caption_chunker import *  # noqa: F401, F403
