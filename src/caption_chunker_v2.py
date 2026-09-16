"""Compatibility shim for caption_chunker_v2 (formerly at src/ root).

Canonical implementation now lives in `src._2_speech.caption_chunker_v2`.
"""

from __future__ import annotations

import sys
import src._2_speech.caption_chunker_v2 as _canonical

sys.modules[__name__] = _canonical

from src._2_speech.caption_chunker_v2 import *  # noqa: F401, F403
