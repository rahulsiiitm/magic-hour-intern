"""Compatibility shim for acronyms (formerly at src/ root).

Canonical implementation now lives in `src._2_speech.acronyms`.
"""

from __future__ import annotations

import sys
import src._2_speech.acronyms as _canonical

sys.modules[__name__] = _canonical

from src._2_speech.acronyms import *  # noqa: F401, F403
