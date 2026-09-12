"""Font resources and reusable typography pairs, independent of caption semantics."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from functools import lru_cache
import unicodedata
import json

from PIL import ImageFont


FONTS_DIR = Path(__file__).resolve().parent / "fonts"


@dataclass(frozen=True)
class FontConfig:
    key: str
    display_name: str
    path: Path
    license: str | None = None
    optical_scale: float = 1.0
    baseline_shift_em: float = 0.0
    optical_center_x_offset_frac: float = 0.0
    source: str | None = None
    license_file: str | None = None
    family: str = ""
    category: str = ""
    semantic_tags: tuple[str, ...] = ()
    recommended_roles: tuple[str, ...] = ()
    cautions: str = ""
    weight: int = 400
    italic: bool = False
    # Variable files render their built-in defaults; no arbitrary axes reach the LLM.
    variable_axes: tuple[tuple[str, float, float, float], ...] = ()

    def __post_init__(self):
        if not (-0.03 <= self.optical_center_x_offset_frac <= 0.03):
            raise ValueError(
                f"optical_center_x_offset_frac must be in [-0.03, 0.03], got {self.optical_center_x_offset_frac}"
            )


@dataclass(frozen=True)
class FontPair:
    key: str
    display_name: str
    primary_font: str
    highlight_font: str
    primary_scale: float = 1.0
    highlight_scale: float = 1.0
    primary_baseline_shift_em: float | None = None
    highlight_baseline_shift_em: float | None = None


FONT_REGISTRY = {
    "italianno_regular": FontConfig(
        "italianno_regular", "Italianno", FONTS_DIR / "Italianno-Regular.ttf",
        "OFL-1.1", optical_scale=1.20,
        source="https://github.com/google/fonts/tree/main/ofl/italianno",
        license_file="OFL-Italianno.txt",
    ),
    "great_vibes_regular": FontConfig(
        "great_vibes_regular", "Great Vibes", FONTS_DIR / "GreatVibes-Regular.ttf",
        "OFL-1.1", optical_scale=1.10,
        source="https://github.com/google/fonts/tree/main/ofl/greatvibes",
        license_file="OFL-GreatVibes.txt",
    ),
    "parisienne_regular": FontConfig(
        "parisienne_regular", "Parisienne", FONTS_DIR / "Parisienne-Regular.ttf",
        "OFL-1.1", optical_scale=1.10,
        source="https://github.com/google/fonts/tree/main/ofl/parisienne",
        license_file="OFL-Parisienne.txt",
    ),
    "roboto_bold": FontConfig(
        "roboto_bold", "Roboto Bold", FONTS_DIR / "Roboto-Bold.ttf",
        "OFL-1.1", optical_scale=1.0,
        source="https://github.com/google/fonts/tree/main/ofl/roboto",
        license_file="OFL-Roboto.txt",
    ),
    "montserrat_bold": FontConfig(
        "montserrat_bold", "Montserrat Bold", FONTS_DIR / "Montserrat-Bold.ttf",
        "OFL-1.1", source="https://github.com/JulietaUla/Montserrat",
        license_file="OFL.txt",
    ),
    "allura_regular": FontConfig(
        "allura_regular", "Allura Regular", FONTS_DIR / "Allura-Regular.ttf",
        # optical_scale=1.20 compensates for Allura's generous ascenders/descenders.
        # baseline_shift_em=-0.030 grounds the enlarged script word on the primary baseline.
        # optical_center_x_offset_frac=-0.012 corrects for rightward visual slant in script glyphs.
        "OFL-1.1", optical_scale=1.20, baseline_shift_em=-0.030,
        optical_center_x_offset_frac=-0.012,
        source="https://github.com/google/fonts/tree/main/ofl/allura",
        license_file="OFL-Allura.txt",
    ),
    "montserrat_extra_bold": FontConfig(
        "montserrat_extra_bold", "Montserrat ExtraBold",
        FONTS_DIR / "Montserrat-ExtraBold.ttf", "OFL-1.1",
        source="https://github.com/JulietaUla/Montserrat",
        license_file="OFL.txt",
    ),
    "instrument_serif_italic": FontConfig(
        "instrument_serif_italic", "Instrument Serif Italic",
        FONTS_DIR / "InstrumentSerif-Italic.ttf", "OFL-1.1",
        source="https://github.com/Instrument/instrument-serif",
        license_file="OFL-InstrumentSerif.txt",
    ),
    "space_grotesk_medium": FontConfig(
        "space_grotesk_medium", "Space Grotesk Medium",
        FONTS_DIR / "SpaceGrotesk-Medium.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/spacegrotesk",
        license_file="OFL-SpaceGrotesk.txt",
    ),
    "space_grotesk_bold": FontConfig(
        "space_grotesk_bold", "Space Grotesk Bold",
        FONTS_DIR / "SpaceGrotesk-Bold.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/spacegrotesk",
        license_file="OFL-SpaceGrotesk.txt",
    ),
    "inter_medium": FontConfig(
        "inter_medium", "Inter Medium", FONTS_DIR / "Inter-Medium.ttf",
        "OFL-1.1", source="https://github.com/google/fonts/tree/main/ofl/inter",
        license_file="OFL-Inter.txt",
    ),
    "inter_bold": FontConfig(
        "inter_bold", "Inter Bold", FONTS_DIR / "Inter-Bold.ttf",
        "OFL-1.1", source="https://github.com/google/fonts/tree/main/ofl/inter",
        license_file="OFL-Inter.txt",
    ),
    "manrope_medium": FontConfig(
        "manrope_medium", "Manrope Medium", FONTS_DIR / "Manrope-Medium.ttf",
        "OFL-1.1", source="https://github.com/google/fonts/tree/main/ofl/manrope",
        license_file="OFL-Manrope.txt",
    ),
    "manrope_extra_bold": FontConfig(
        "manrope_extra_bold", "Manrope ExtraBold",
        FONTS_DIR / "Manrope-ExtraBold.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/manrope",
        license_file="OFL-Manrope.txt",
    ),
    "poppins_semibold": FontConfig(
        "poppins_semibold", "Poppins SemiBold", FONTS_DIR / "Poppins-SemiBold.ttf",
        "OFL-1.1", source="https://github.com/google/fonts/tree/main/ofl/poppins",
        license_file="OFL-Poppins.txt",
    ),
    "poppins_extra_bold": FontConfig(
        "poppins_extra_bold", "Poppins ExtraBold",
        FONTS_DIR / "Poppins-ExtraBold.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/poppins",
        license_file="OFL-Poppins.txt",
    ),
    "anton_regular": FontConfig(
        "anton_regular", "Anton Regular", FONTS_DIR / "Anton-Regular.ttf",
        "OFL-1.1", source="https://github.com/google/fonts/tree/main/ofl/anton",
        license_file="OFL-Anton.txt",
    ),
    "barlow_condensed_semibold": FontConfig(
        "barlow_condensed_semibold", "Barlow Condensed SemiBold",
        FONTS_DIR / "BarlowCondensed-SemiBold.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/barlowcondensed",
        license_file="OFL-BarlowCondensed.txt",
    ),
    "barlow_condensed_bold": FontConfig(
        "barlow_condensed_bold", "Barlow Condensed Bold",
        FONTS_DIR / "BarlowCondensed-Bold.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/barlowcondensed",
        license_file="OFL-BarlowCondensed.txt",
    ),
    "rajdhani_semibold": FontConfig(
        "rajdhani_semibold", "Rajdhani SemiBold", FONTS_DIR / "Rajdhani-SemiBold.ttf",
        "OFL-1.1", source="https://github.com/google/fonts/tree/main/ofl/rajdhani",
        license_file="OFL-Rajdhani.txt",
    ),
    "rajdhani_bold": FontConfig(
        "rajdhani_bold", "Rajdhani Bold", FONTS_DIR / "Rajdhani-Bold.ttf",
        "OFL-1.1", source="https://github.com/google/fonts/tree/main/ofl/rajdhani",
        license_file="OFL-Rajdhani.txt",
    ),
    "cormorant_garamond_semibold": FontConfig(
        "cormorant_garamond_semibold", "Cormorant Garamond SemiBold",
        FONTS_DIR / "CormorantGaramond-SemiBold.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/cormorantgaramond",
        license_file="OFL-CormorantGaramond.txt",
    ),
    "cormorant_garamond_bold": FontConfig(
        "cormorant_garamond_bold", "Cormorant Garamond Bold",
        FONTS_DIR / "CormorantGaramond-Bold.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/cormorantgaramond",
        license_file="OFL-CormorantGaramond.txt",
    ),
    "playfair_display_semibold": FontConfig(
        "playfair_display_semibold", "Playfair Display SemiBold",
        FONTS_DIR / "PlayfairDisplay-SemiBold.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/playfairdisplay",
        license_file="OFL-PlayfairDisplay.txt",
    ),
    "playfair_display_bold": FontConfig(
        "playfair_display_bold", "Playfair Display Bold",
        FONTS_DIR / "PlayfairDisplay-Bold.ttf", "OFL-1.1",
        source="https://github.com/google/fonts/tree/main/ofl/playfairdisplay",
        license_file="OFL-PlayfairDisplay.txt",
    ),
    "caveat_bold": FontConfig(
        "caveat_bold", "Caveat Bold", FONTS_DIR / "Caveat-Bold.ttf",
        "OFL-1.1", source="https://github.com/google/fonts/tree/main/ofl/caveat",
        license_file="OFL-Caveat.txt",
    ),
}


def _register_bundled_library():
    families = json.loads((FONTS_DIR / "semantic_metadata.json").read_text(encoding="utf-8"))
    catalog = json.loads((FONTS_DIR / "catalog.json").read_text(encoding="utf-8"))
    if catalog["version"] != 1:
        raise ValueError("Unsupported bundled font catalog version")
    seen = set()
    for row in catalog["fonts"]:
        key = row["key"]
        if key in seen:
            raise ValueError(f"Duplicate bundled font key: {key}")
        seen.add(key)
        path = FONTS_DIR / row["path"]
        if not path.resolve().is_relative_to(FONTS_DIR.resolve()):
            raise ValueError("Font catalog path outside bundled library")
        family = families[row["family"]]
        metadata = dict(family=row["family"], category=family["category"],
            semantic_tags=tuple(family["tags"]), recommended_roles=tuple(family["recommended_roles"]),
            cautions=family["cautions"], weight=row["weight"], italic=row["italic"],
            variable_axes=tuple((a["tag"],a["minimum"],a["default"],a["maximum"]) for a in row["axes"]))
        if key in FONT_REGISTRY:
            if FONT_REGISTRY[key].path != path:
                raise ValueError(f"Library cannot replace compatibility font: {key}")
            FONT_REGISTRY[key] = replace(FONT_REGISTRY[key], **metadata)
        else:
            FONT_REGISTRY[key] = FontConfig(key,row["display_name"],path,row["license"],
                source=row["source"],license_file=row["license_file"], **metadata)


_register_bundled_library()


def creative_font_catalog():
    """Compact shared family guidance and every available registered face."""
    fonts, families = {}, {}
    for key, font in sorted(FONT_REGISTRY.items()):
        if not font.path.is_file():
            continue
        fonts[key] = (f"{font.family}: {font.display_name}; weight {font.weight}"
                      + ("; italic" if font.italic else "")
                      + ("; variable default axes" if font.variable_axes else ""))
        families[font.family] = dict(category=font.category, tags=list(font.semantic_tags),
            recommended_roles=list(font.recommended_roles), cautions=font.cautions)
    return fonts, families


FONT_PAIRS = {
    "veed_script": FontPair(
        "veed_script", "Veed Script", "montserrat_bold", "allura_regular",
        # Allura's font compensation is 1.20: 1.375 * 1.20 = 1.65 resolved.
        # Previous: 1.25 * 1.20 = 1.50 resolved.
        primary_scale=1.0, highlight_scale=1.375,
    ),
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
                    "optical_scale": font.optical_scale,
                    "baseline_shift_em": font.baseline_shift_em,
                    "source": font.source, "license_file": font.license_file}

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
        if not isfinite(font.baseline_shift_em):
            raise ValueError(f"Font {key!r}: baseline shift must be finite.")
        fonts.append(font)
    for role, shift in (
        ("primary", definition.primary_baseline_shift_em),
        ("highlight", definition.highlight_baseline_shift_em),
    ):
        if shift is not None and not isfinite(shift):
            raise ValueError(
                f"Font pair {definition.key!r}: {role} baseline shift must be finite."
            )
    return ResolvedTypography(definition, fonts[0], fonts[1])


@lru_cache(maxsize=256)
def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


@dataclass(frozen=True)
class TextRun:
    """One measured run; drawing consumes these exact glyph origins and bounds."""

    font: ImageFont.FreeTypeFont
    glyphs: tuple[tuple[str, float], ...]
    advance: float
    bbox: tuple[float, float, float, float]
    baseline_shift: float

    @property
    def width(self) -> float:
        return max(self.advance, self.bbox[2]) - min(0.0, self.bbox[0])

    def draw(
        self,
        draw,
        xy,
        fill,
        *,
        stroke_width: int = 0,
        stroke_fill=None,
    ) -> None:
        for text, offset in self.glyphs:
            draw.text((xy[0] + offset, xy[1] + self.baseline_shift), text,
                      font=self.font, anchor="ls", fill=fill,
                      stroke_width=stroke_width, stroke_fill=stroke_fill)


@lru_cache(maxsize=8192)
def measure_text(path: str, size: int, text: str, tracking_em: float = 0.0,
                 baseline_shift_em: float = 0.0) -> TextRun:
    """Preserve whole-run shaping at zero tracking; otherwise apply explicit advances.

    Combining marks stay attached. Pair kerning is retained for the primary
    Latin font. Script is always drawn as a complete shaped run at zero tracking.
    No bitmap stretching is used. Bounds include optical baseline compensation.
    """
    font = load_font(path, size)
    shift = size * baseline_shift_em
    if not text:
        return TextRun(font, (), 0.0, (0, 0, 0, 0), shift)
    if tracking_em == 0:
        glyphs = ((text, 0.0),)
        advance = font.getlength(text)
    else:
        clusters = []
        for char in text:
            if unicodedata.combining(char) and clusters:
                clusters[-1] += char
            else:
                clusters.append(char)
        origins = []
        advance = 0.0
        for i, cluster in enumerate(clusters):
            origins.append((cluster, advance))
            if i + 1 < len(clusters):
                nxt = clusters[i + 1]
                advance += font.getlength(cluster + nxt) - font.getlength(nxt) + size * tracking_em
            else:
                advance += font.getlength(cluster)
        glyphs = tuple(origins)
    boxes = [(x + b[0], b[1] + shift, x + b[2], b[3] + shift)
             for chunk, x in glyphs for b in [font.getbbox(chunk, anchor="ls")]]
    bbox = (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))
    return TextRun(font, glyphs, advance, bbox, shift)


def measure_word(style, text: str, role, scale: float, resolved_font_path=None) -> TextRun:
    """Single role/metric adapter shared by V3 layout and rendering."""
    if resolved_font_path is not None:
        return measure_text(resolved_font_path, max(1, round(style.font_size * scale)), text)
    # Enum wire values remain compatible with saved V1/V2 state metadata.
    role_name = getattr(role, "name", str(role))
    if role_name == "NUMERIC" and getattr(style, "numeric_font_path", ""):
        font_path = style.numeric_font_path
        tracking = style.primary_tracking_em
        shift = style.primary_baseline_shift_em
    elif role_name == "HIGHLIGHT":
        font_path = style.editorial_font_path if style.editorial_font_path else style.font_path
        tracking = style.highlight_tracking_em
        shift = style.highlight_baseline_shift_em
    else:
        font_path = style.font_path
        tracking = style.primary_tracking_em
        shift = style.primary_baseline_shift_em
    return measure_text(
        font_path,
        max(1, round(style.font_size * scale)), text,
        tracking,
        shift,
    )


def shadow_padding(style) -> int:
    from math import ceil
    pad = ceil(abs(style.shadow_offset) + 3 * style.shadow_blur) + 2
    if getattr(style, "white_glow_enabled", False):
        glow_blur = style.font_size * getattr(style, "white_glow_blur_ratio", 0.08)
        glow_pad = ceil(3 * glow_blur) + 2
        pad = max(pad, glow_pad)
    pad = max(pad, getattr(style, "outline_width", 0) + 2)
    if getattr(style, "backplate_enabled", False):
        plate_pad = ceil(
            style.font_size * getattr(style, "backplate_padding_ratio", 0.14)
        )
        pad = max(pad, plate_pad + 2)
    return pad
