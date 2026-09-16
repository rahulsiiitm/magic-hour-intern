"""Compatibility shim for chunking_rules (formerly at src/ root).

Canonical implementation now lives in `src._2_speech.chunking_rules`.
"""

from __future__ import annotations

import sys
import src._2_speech.chunking_rules as _canonical

sys.modules[__name__] = _canonical

from src._2_speech.chunking_rules import *  # noqa: F401, F403
