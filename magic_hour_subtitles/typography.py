"""Font resources and reusable typography pairs, independent of caption semantics."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path


FONTS_DIR = Path(__file__).resolve().parent / "fonts"


@dataclass(frozen=True)
class FontConfig:
    key: str
    display_name: str
    path: Path
    license: str | None = None
    optical_scale: float = 1.0


@dataclass(frozen=True)
class FontPair:
    key: str
    display_name: str
    primary_font: str
    highlight_font: str
    primary_scale: float = 1.0
    highlight_scale: float = 1.0


FONT_REGISTRY = {
    "montserrat_extra_bold": FontConfig(
        "montserrat_extra_bold", "Montserrat ExtraBold",
        FONTS_DIR / "Montserrat-ExtraBold.ttf", "OFL-1.1",
    ),
    "instrument_serif_italic": FontConfig(
        "instrument_serif_italic", "Instrument Serif Italic",
        FONTS_DIR / "InstrumentSerif-Italic.ttf", "OFL-1.1",
    ),
}

FONT_PAIRS = {
    "modern_editorial": FontPair(
        "modern_editorial", "Modern Editorial",
        "montserrat_extra_bold", "instrument_serif_italic",
        primary_scale=1.0, highlight_scale=1.12,
    ),
}


@dataclass(frozen=True)
class ResolvedTypography:
    pair: FontPair
    primary_font: FontConfig
    highlight_font: FontConfig

    @property
    def primary_scale(self) -> float:
        return self.pair.primary_scale * self.primary_font.optical_scale

    @property
    def highlight_scale(self) -> float:
        return self.pair.highlight_scale * self.highlight_font.optical_scale

    def to_metadata(self) -> dict:
        """JSON-safe, fixed-order metadata without timestamps or object reprs."""
        def font_metadata(font: FontConfig) -> dict:
            return {"key": font.key, "display_name": font.display_name,
                    "path": str(font.path), "license": font.license,
                    "optical_scale": font.optical_scale}

        return {
            "key": self.pair.key, "display_name": self.pair.display_name,
            "primary_font": font_metadata(self.primary_font),
            "highlight_font": font_metadata(self.highlight_font),
            "primary_scale": self.primary_scale,
            "highlight_scale": self.highlight_scale,
            "pair_primary_scale": self.pair.primary_scale,
            "pair_highlight_scale": self.pair.highlight_scale,
        }


def resolve_font_pair(pair: str | FontPair) -> ResolvedTypography:
    """Resolve a registered preset or an explicit pair of registered fonts.

    Explicit pairs support future independent font choices without registering
    another preset. No font substitution is allowed on this path.
    """
    if isinstance(pair, str):
        try:
            definition = FONT_PAIRS[pair]
        except KeyError:
            raise ValueError(f"Unknown font pair {pair!r}. Available: {', '.join(sorted(FONT_PAIRS))}") from None
        if definition.key != pair:
            raise ValueError(f"Font pair registry key {pair!r} does not match {definition.key!r}.")
    elif isinstance(pair, FontPair):
        definition = pair
    else:
        raise TypeError("font_pair must be a registered key or FontPair.")

    fonts = []
    for role, key, scale in (
        ("primary", definition.primary_font, definition.primary_scale),
        ("highlight", definition.highlight_font, definition.highlight_scale),
    ):
        if key not in FONT_REGISTRY:
            raise ValueError(f"Font pair {definition.key!r}: unknown {role} font {key!r}.")
        font = FONT_REGISTRY[key]
        if font.key != key:
            raise ValueError(f"Font registry key {key!r} does not match {font.key!r}.")
        if not Path(font.path).is_file():
            raise FileNotFoundError(f"Font pair {definition.key!r}: {role} font {key!r} file not found: {font.path}")
        if any(not isfinite(value) or value <= 0 for value in (scale, font.optical_scale, scale * font.optical_scale)):
            raise ValueError(f"Font pair {definition.key!r}: {role} scales must be finite and positive.")
        fonts.append(font)
    return ResolvedTypography(definition, fonts[0], fonts[1])
