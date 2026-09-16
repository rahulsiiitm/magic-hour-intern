"""Compatibility shim for podcast_short_form (formerly at src/ root).

Canonical implementation now lives in `src._3_creative.style.podcast_short_form`.
"""

from __future__ import annotations

import sys
import src._3_creative.style.podcast_short_form as _canonical

sys.modules[__name__] = _canonical

from src._3_creative.style.podcast_short_form import *  # noqa: F401, F403
