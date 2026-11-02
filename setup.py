"""Bundle runtime assets into built wheels and source distributions.

Fonts (with their license files) and the tracked YuNet face model live in the
repository's ``assets/`` so source checkouts and editable installs use them in
place. ``MANIFEST.in`` carries them into the sdist; a built wheel has no
checkout, so ``build_py`` copies exactly those runtime assets to
``magic_hour_subtitles/assets/`` inside the package, where
``typography.FONTS_DIR`` and ``core.models.resolve_bundled_reference`` look
first. Evaluation media (``assets/inputs``) and local model weights are never
packaged.

A font family whose README records ``LICENSE STATUS: PENDING`` is left out of
both distributions until its license is in place (docs/FONT_LIBRARY.md);
templates that need it then fail at selection with an explicit error.
"""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

ROOT = Path(__file__).resolve().parent
PACKAGED_MODELS = ("face_detection_yunet_2023mar.onnx",)
PENDING_LICENSE_MARKER = "LICENSE STATUS: PENDING"


def pending_license_families(fonts: Path) -> set[str]:
    """Font family folders whose README marks the license as pending."""
    return {
        readme.parent.name
        for readme in fonts.glob("*/README*")
        if PENDING_LICENSE_MARKER in readme.read_text(encoding="utf-8", errors="replace")
    }


class BuildPyWithAssets(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib) / "magic_hour_subtitles" / "assets"
        fonts = ROOT / "assets" / "fonts"
        if not fonts.is_dir():
            raise FileNotFoundError(f"Runtime fonts are missing: {fonts}")
        pending = pending_license_families(fonts)
        # build/ persists between builds: start clean so a font excluded since
        # an earlier build cannot ride along into the new wheel.
        shutil.rmtree(target / "fonts", ignore_errors=True)
        shutil.copytree(
            fonts, target / "fonts", dirs_exist_ok=True,
            ignore=lambda folder, names: [n for n in names if Path(folder) == fonts and n in pending]
            + [n for n in names if n == "__pycache__"],
        )
        (target / "models").mkdir(parents=True, exist_ok=True)
        for name in PACKAGED_MODELS:
            shutil.copy2(ROOT / "assets" / "models" / name, target / "models" / name)


class SdistWithoutPendingFonts(sdist):
    def make_release_tree(self, base_dir, files):
        pending = pending_license_families(ROOT / "assets" / "fonts")
        excluded = tuple(f"assets/fonts/{family}/" for family in pending)
        files = [f for f in files if not f.replace("\\", "/").startswith(excluded)]
        super().make_release_tree(base_dir, files)


if __name__ == "__main__":
    setup(cmdclass={"build_py": BuildPyWithAssets, "sdist": SdistWithoutPendingFonts})
