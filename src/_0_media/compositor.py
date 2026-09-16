"""Deprecated compatibility shim for video compositing (formerly Layer 0).

Canonical implementation now lives in `src._5_render.compositor`.
This module is preserved solely for backward compatibility.
"""

from __future__ import annotations

import sys
import src._5_render.compositor as _canonical

# Forward all attributes and alias sys.modules so patches on this module
# or the canonical module affect the same single module object.
sys.modules[__name__] = _canonical

from src._5_render.compositor import *  # noqa: F401, F403
