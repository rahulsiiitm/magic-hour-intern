# PyInstaller spec for Magic Hour Dynamic Subtitles
#
# Bundles the CLI, font files, and the imageio-ffmpeg binary into a
# single standalone executable.
#
# Usage:
#   pip install pyinstaller
#   pyinstaller magic_hour_subtitles.spec
#
# Output lands in dist/magic-hour-subtitles (or dist/magic-hour-subtitles.exe on Windows)

import os
import sys
from pathlib import Path

import imageio_ffmpeg

block_cipher = None

# Locate the bundled FFmpeg binary from imageio-ffmpeg
ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
ffmpeg_binaries_dir = str(Path(ffmpeg_exe).parent)

# Locate our bundled font
font_dir = os.path.join("assets", "fonts")

a = Analysis(
    ["src/__main__.py"],
    pathex=[],
    binaries=[],
    datas=[
        # Bundle our font files
        (font_dir, "assets/fonts"),
        # Bundle the imageio-ffmpeg binary
        (ffmpeg_binaries_dir, "imageio_ffmpeg/binaries"),
    ],
    hiddenimports=[
        "src",
        "src.caption_analysis",
        "src.caption_chunker",
        "src.cli",
        "src.compositor",
        "src.display_text",
        "src.ffmpeg",
        "src.layout",
        "src.models",
        "src.occlusion",
        "src.pipeline",
        "src.placement",
        "src.presets",
        "src.renderer",
        "src.speech",
        "src.speech.transcription",
        "src.speech.alignment",
        "src.speech.prosody",
        "src.speech.prominence",
        "src.vision",
        "imageio_ffmpeg",
        "imageio_ffmpeg.binaries",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="magic-hour-subtitles",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
