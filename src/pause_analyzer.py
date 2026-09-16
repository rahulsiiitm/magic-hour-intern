"""Compatibility shim for pause_analyzer (formerly at src/ root).

Canonical implementation now lives in `src._2_speech.pause_analyzer`.
"""

from __future__ import annotations

import sys
import src._2_speech.pause_analyzer as _canonical

sys.modules[__name__] = _canonical

from src._2_speech.pause_analyzer import *  # noqa: F401, F403
