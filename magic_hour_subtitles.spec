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
        "src._3_creative.planning.caption_analysis",
        "src._2_speech.caption_chunker",
        "src.cli",
        "src._5_render.compositor",
        "src._3_creative.typography.display_text",
        "src._0_media.ffmpeg",
        "src._4_layout.layout",
        "src.core.models",
        "src._3_creative.placement.occlusion_policy",
        "src.pipeline",
        "src._3_creative.placement.placement",
        "src._3_creative.style.presets",
        "src._5_render.renderer",
        "src._2_speech",
        "src._2_speech.transcription",
        "src._2_speech.alignment",
        "src._2_speech.prosody",
        "src._2_speech.prominence",
        "src._1_understanding.vision",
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
