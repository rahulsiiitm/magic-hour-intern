"""Magic Hour caption engine.

Run diagnostics are emitted on the ``magic_hour_subtitles`` logger (INFO for the
stage report, WARNING for degraded routes). The package installs no output
handler: embedding applications configure logging; the CLI prints them.
"""

import logging

__version__ = "0.1.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())
