"""Compatibility shim for vision analysis (formerly at src/ root).

Canonical implementation now lives in `src._1_understanding.vision`.
"""

from __future__ import annotations

import sys
import src._1_understanding.vision as _canonical

sys.modules[__name__] = _canonical

from src._1_understanding.vision import *  # noqa: F401, F403
