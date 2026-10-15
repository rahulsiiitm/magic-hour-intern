"""Bundle runtime assets into built wheels.

Fonts (with their license files) and the tracked YuNet face model live in the
repository's ``assets/`` so source checkouts and editable installs use them in
place. A built wheel has no checkout, so ``build_py`` copies exactly those
runtime assets to ``magic_hour_subtitles/assets/`` inside the package, where
``typography.FONTS_DIR`` and ``core.models.resolve_bundled_reference`` look
first. Evaluation media (``assets/inputs``) and local model weights are never
packaged.
"""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
PACKAGED_MODELS = ("face_detection_yunet_2023mar.onnx",)


class BuildPyWithAssets(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib) / "magic_hour_subtitles" / "assets"
        fonts = ROOT / "assets" / "fonts"
        if not fonts.is_dir():
            raise FileNotFoundError(f"Runtime fonts are missing: {fonts}")
        shutil.copytree(fonts, target / "fonts", dirs_exist_ok=True)
        (target / "models").mkdir(parents=True, exist_ok=True)
        for name in PACKAGED_MODELS:
            shutil.copy2(ROOT / "assets" / "models" / name, target / "models" / name)


setup(cmdclass={"build_py": BuildPyWithAssets})
