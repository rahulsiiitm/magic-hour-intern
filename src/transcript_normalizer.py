"""Compatibility shim for transcript_normalizer (formerly at src/ root).

Canonical implementation now lives in `src._2_speech.transcript_normalizer`.
"""

from __future__ import annotations

import sys
import src._2_speech.transcript_normalizer as _canonical

sys.modules[__name__] = _canonical

from src._2_speech.transcript_normalizer import *  # noqa: F401, F403
