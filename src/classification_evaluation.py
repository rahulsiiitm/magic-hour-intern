"""Compatibility shim for classification_evaluation (formerly at src/ root).

Canonical implementation now lives in `src._1_understanding.classification_evaluation`.
"""

from __future__ import annotations

import sys
import src._1_understanding.classification_evaluation as _canonical

sys.modules[__name__] = _canonical

from src._1_understanding.classification_evaluation import *  # noqa: F401, F403
