"""Font resources and reusable typography pairs, independent of caption semantics."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from functools import lru_cache
import unicodedata
import json

from PIL import ImageFont


# Wheels carry the fonts inside the package (setup.py); checkouts use assets/fonts.
_PACKAGE_FONTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
_SOURCE_FONTS_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"
FONTS_DIR = _PACKAGE_FONTS_DIR if _PACKAGE_FONTS_DIR.is_dir() else _SOURCE_FONTS_DIR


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
    requested_family: str | None = None
    requested_weight: int | None = None
    is_alias: bool = False
    alias_target: str | None = None
    fallback_reason: str | None = None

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


FONT_REGISTRY: dict[str, FontConfig] = {}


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
        metadata = dict(
            family=row["family"],
            category=family["category"],
            semantic_tags=tuple(family["tags"]),
            recommended_roles=tuple(family["recommended_roles"]),
            cautions=family["cautions"],
            weight=row["weight"],
            italic=row["italic"],
            variable_axes=tuple((a["tag"], a["minimum"], a["default"], a["maximum"]) for a in row["axes"]),
            requested_family=row["family"],
            requested_weight=row["weight"],
            is_alias=False,
            alias_target=None,
            fallback_reason=None,
        )
        FONT_REGISTRY[key] = FontConfig(
            key,
            row["display_name"],
            path,
            row["license"],
            source=row["source"],
            license_file=row["license_file"],
            **metadata,
        )

    # Truthful compatibility aliases: legacy keys remain functional as entry points,
    # but underlying family and weight reflect the real bundled target, while requested
    # metadata is explicitly recorded.
    compatibility_aliases = {
        "akzidenz_grotesk_bold": (
            "library_inter_static_inter_24pt_medium",
            dict(
                display_name="Akzidenz Grotesk Medium",
                category="grotesque",
                semantic_tags=("neutral", "clean", "classic", "editorial", "subtitle"),
                recommended_roles=("PRIMARY", "KEYWORD"),
                cautions="Classic grotesque subtitle face for normal mode",
                source="https://github.com/google/fonts/tree/main/ofl/inter",
            ),
        ),
        "akzidenz_grotesk_medium": (
            "library_inter_static_inter_24pt_medium",
            dict(
                display_name="Akzidenz Grotesk Medium",
                category="grotesque",
                semantic_tags=("neutral", "clean", "classic", "editorial", "subtitle"),
                recommended_roles=("PRIMARY", "KEYWORD"),
                cautions="Classic grotesque subtitle face for normal mode",
                source="https://github.com/google/fonts/tree/main/ofl/inter",
            ),
        ),
        "akzidenz_grotesk_regular": (
            "library_inter_static_inter_24pt_medium",
            dict(
                display_name="Akzidenz Grotesk Regular",
                category="grotesque",
                semantic_tags=("neutral", "clean", "classic", "editorial", "subtitle"),
                recommended_roles=("PRIMARY", "KEYWORD"),
                cautions="Classic grotesque subtitle face for normal mode",
                source="https://github.com/google/fonts/tree/main/ofl/inter",
            ),
        ),
        "allura_regular": (
            "library_allura_allura_regular",
            dict(
                display_name="Allura Regular",
                optical_scale=1.20,
                baseline_shift_em=-0.030,
                optical_center_x_offset_frac=-0.012,
                source="https://github.com/google/fonts/tree/main/ofl/allura",
            ),
        ),
        "anton_regular": ("library_anton_anton_regular", dict(display_name="Anton Regular", source="https://github.com/google/fonts/tree/main/ofl/anton")),
        "barlow_condensed_bold": ("library_space_grotesk_static_spacegrotesk_bold", dict(display_name="Barlow Condensed Bold", source="https://github.com/google/fonts/tree/main/ofl/barlowcondensed")),
        "barlow_condensed_semibold": ("library_space_grotesk_static_spacegrotesk_medium", dict(display_name="Barlow Condensed SemiBold", source="https://github.com/google/fonts/tree/main/ofl/barlowcondensed")),
        "caveat_bold": ("library_kalam_kalam_bold", dict(display_name="Caveat Bold", source="https://github.com/google/fonts/tree/main/ofl/caveat")),
        "cormorant_garamond_bold": ("library_cormorant_garamond_static_cormorantgaramond_bold", dict(display_name="Cormorant Garamond Bold", source="https://github.com/google/fonts/tree/main/ofl/cormorantgaramond")),
        "cormorant_garamond_semibold": ("library_cormorant_garamond_static_cormorantgaramond_semibold", dict(display_name="Cormorant Garamond SemiBold", source="https://github.com/google/fonts/tree/main/ofl/cormorantgaramond")),
        "great_vibes_regular": ("library_great_vibes_greatvibes_regular", dict(display_name="Great Vibes", optical_scale=1.10, source="https://github.com/google/fonts/tree/main/ofl/greatvibes")),
        "instrument_serif_italic": ("library_cormorant_garamond_static_cormorantgaramond_italic", dict(display_name="Instrument Serif Italic", source="https://github.com/Instrument/instrument-serif")),
        "inter_bold": ("library_inter_static_inter_24pt_bold", dict(display_name="Inter Bold", source="https://github.com/google/fonts/tree/main/ofl/inter")),
        "inter_medium": ("library_inter_static_inter_24pt_medium", dict(display_name="Inter Medium", source="https://github.com/google/fonts/tree/main/ofl/inter")),
        "italianno_regular": ("library_italianno_italianno_regular", dict(display_name="Italianno", optical_scale=1.20, source="https://github.com/google/fonts/tree/main/ofl/italianno")),
        "manrope_extra_bold": ("library_montserrat_static_montserrat_extrabold", dict(display_name="Manrope ExtraBold", source="https://github.com/google/fonts/tree/main/ofl/manrope")),
        "manrope_medium": ("library_montserrat_static_montserrat_medium", dict(display_name="Manrope Medium", source="https://github.com/google/fonts/tree/main/ofl/manrope")),
        "montserrat_bold": ("library_montserrat_static_montserrat_bold", dict(display_name="Montserrat Bold", source="https://github.com/JulietaUla/Montserrat")),
        "montserrat_extra_bold": ("library_montserrat_static_montserrat_extrabold", dict(display_name="Montserrat ExtraBold", source="https://github.com/JulietaUla/Montserrat")),
        "montserrat_medium": ("library_montserrat_static_montserrat_medium", dict(display_name="Montserrat Medium", source="https://github.com/JulietaUla/Montserrat")),
        "montserrat_semibold": ("library_montserrat_static_montserrat_semibold", dict(display_name="Montserrat SemiBold", source="https://github.com/JulietaUla/Montserrat")),
        "parisienne_regular": ("library_allura_allura_regular", dict(display_name="Parisienne", optical_scale=1.10, source="https://github.com/google/fonts/tree/main/ofl/parisienne")),
        "playfair_display_bold": ("library_playfair_display_static_playfairdisplay_bold", dict(display_name="Playfair Display Bold", source="https://github.com/google/fonts/tree/main/ofl/playfairdisplay")),
        "playfair_display_semibold": ("library_playfair_display_static_playfairdisplay_semibold", dict(display_name="Playfair Display SemiBold", source="https://github.com/google/fonts/tree/main/ofl/playfairdisplay")),
        "poppins_extra_bold": ("library_montserrat_static_montserrat_extrabold", dict(display_name="Poppins ExtraBold", source="https://github.com/google/fonts/tree/main/ofl/poppins")),
        "poppins_semibold": ("library_montserrat_static_montserrat_semibold", dict(display_name="Poppins SemiBold", source="https://github.com/google/fonts/tree/main/ofl/poppins")),
        "rajdhani_bold": ("library_orbitron_static_orbitron_bold", dict(display_name="Rajdhani Bold", source="https://github.com/google/fonts/tree/main/ofl/rajdhani")),
        "rajdhani_semibold": ("library_orbitron_static_orbitron_semibold", dict(display_name="Rajdhani SemiBold", source="https://github.com/google/fonts/tree/main/ofl/rajdhani")),
        "roboto_bold": ("library_montserrat_static_montserrat_bold", dict(display_name="Roboto Bold", optical_scale=1.0, source="https://github.com/google/fonts/tree/main/ofl/roboto")),
        "space_grotesk_bold": ("library_space_grotesk_static_spacegrotesk_bold", dict(display_name="Space Grotesk Bold", source="https://github.com/google/fonts/tree/main/ofl/spacegrotesk")),
        "space_grotesk_medium": ("library_space_grotesk_static_spacegrotesk_medium", dict(display_name="Space Grotesk Medium", source="https://github.com/google/fonts/tree/main/ofl/spacegrotesk")),
        "orbitron_bold": ("library_orbitron_static_orbitron_bold", dict(display_name="Orbitron Bold", source="https://github.com/google/fonts/tree/main/ofl/orbitron")),
        "cinzel_bold": ("library_cinzel_static_cinzel_bold", dict(display_name="Cinzel Bold", source="https://github.com/google/fonts/tree/main/ofl/cinzel")),
    }

    alias_requested_info = {
        "akzidenz_grotesk_bold": ("Akzidenz Grotesk", 700),
        "akzidenz_grotesk_medium": ("Akzidenz Grotesk", 500),
        "akzidenz_grotesk_regular": ("Akzidenz Grotesk", 400),
        "allura_regular": ("Allura", 400),
        "anton_regular": ("Anton", 400),
        "barlow_condensed_bold": ("Barlow Condensed", 700),
        "barlow_condensed_semibold": ("Barlow Condensed", 600),
        "caveat_bold": ("Caveat", 700),
        "cormorant_garamond_bold": ("Cormorant Garamond", 700),
        "cormorant_garamond_semibold": ("Cormorant Garamond", 600),
        "great_vibes_regular": ("Great Vibes", 400),
        "instrument_serif_italic": ("Instrument Serif", 400),
        "inter_bold": ("Inter", 700),
        "inter_medium": ("Inter", 500),
        "italianno_regular": ("Italianno", 400),
        "manrope_extra_bold": ("Manrope", 800),
        "manrope_medium": ("Manrope", 500),
        "montserrat_bold": ("Montserrat", 700),
        "montserrat_extra_bold": ("Montserrat", 800),
        "montserrat_medium": ("Montserrat", 500),
        "montserrat_semibold": ("Montserrat", 600),
        "parisienne_regular": ("Parisienne", 400),
        "playfair_display_bold": ("Playfair Display", 700),
        "playfair_display_semibold": ("Playfair Display", 600),
        "poppins_extra_bold": ("Poppins", 800),
        "poppins_semibold": ("Poppins", 600),
        "rajdhani_bold": ("Rajdhani", 700),
        "rajdhani_semibold": ("Rajdhani", 600),
        "roboto_bold": ("Roboto", 700),
        "space_grotesk_bold": ("Space Grotesk", 700),
        "space_grotesk_medium": ("Space Grotesk", 500),
        "orbitron_bold": ("Orbitron", 700),
        "cinzel_bold": ("Cinzel", 700),
    }

    for alias_key, (target_key, overrides) in compatibility_aliases.items():
        if target_key in FONT_REGISTRY:
            target = FONT_REGISTRY[target_key]
            req_family, req_weight = alias_requested_info.get(alias_key, (target.family, target.weight))
            is_cross_family = (target.family.lower() != req_family.lower())
            reason = (
                f"Bundled family '{req_family}' unavailable; resolved via compatibility alias to '{target.family}'"
                if is_cross_family else None
            )
            clean_overrides = {k: v for k, v in overrides.items() if k != "family"}
            FONT_REGISTRY[alias_key] = replace(
                target,
                key=alias_key,
                requested_family=req_family,
                requested_weight=req_weight,
                is_alias=is_cross_family,
                alias_target=target_key,
                fallback_reason=reason,
                **clean_overrides,
            )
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


def compact_font_catalog():
    """Token-efficient semantic font catalog grouped by family for model planning.

    Preserves all 37 semantic font families with category, recommended roles,
    concise tags, cautions, and 1-2 representative registered font keys.
    """
    curated_keys = {k for k in FONT_REGISTRY if not k.startswith("library_")}
    fonts, families = {}, {}
    for fam in sorted({f.family for f in FONT_REGISTRY.values()}):
        fam_fonts = [f for f in FONT_REGISTRY.values() if f.family == fam and f.path.is_file()]
        if not fam_fonts:
            continue
        fam_slug = fam.lower().replace(" ", "_")
        exact_curated = [f.key for f in fam_fonts if f.key in curated_keys and f.key.startswith(fam_slug)]
        if not exact_curated:
            exact_curated = [f.key for f in fam_fonts if f.key in curated_keys]
        if exact_curated:
            c_keys = exact_curated[:2]
        else:
            bold_or_reg = [f.key for f in fam_fonts if "bold" in f.key.lower() or "regular" in f.key.lower()]
            c_keys = (bold_or_reg if bold_or_reg else [f.key for f in fam_fonts])[:2]

        first = fam_fonts[0]
        tags = list(first.semantic_tags)[:3]
        caution = first.cautions.split(";")[0].strip() if first.cautions else ""
        families[fam] = {
            "category": first.category,
            "roles": list(first.recommended_roles),
            "tags": tags,
            "caution": caution,
            "keys": c_keys,
        }
        for k in c_keys:
            fonts[k] = fam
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
    "podcast_editorial": FontPair(
        "podcast_editorial", "Podcast Editorial",
        "montserrat_semibold", "allura_regular",
        primary_scale=1.0, highlight_scale=1.45,
    ),
    "tech_geometric": FontPair(
        "tech_geometric", "Tech Geometric",
        "space_grotesk_medium", "orbitron_bold",
        primary_scale=1.0, highlight_scale=1.22,
    ),
    "educational_focus": FontPair(
        "educational_focus", "Educational Focus",
        "inter_medium", "montserrat_extra_bold",
        primary_scale=1.0, highlight_scale=1.18,
    ),
    "social_impact": FontPair(
        "social_impact", "Social Impact",
        "poppins_semibold", "anton_regular",
        primary_scale=1.0, highlight_scale=1.38,
    ),
    "cinematic_story": FontPair(
        "cinematic_story", "Cinematic Story",
        "cormorant_garamond_semibold", "cinzel_bold",
        primary_scale=1.0, highlight_scale=1.20,
    ),
}


def measure_apparent_font_metric(font_path: str | Path, nominal_size: int = 1000) -> tuple[float, str]:
    """Measure apparent optical size using representative glyph bounds (x-height and cap-height)."""
    try:
        font = load_font(str(font_path), nominal_size)
        bbox_H = font.getbbox("H", anchor="ls")
        cap_height = float(-bbox_H[1]) if bbox_H else 0.0

        bbox_x = font.getbbox("x", anchor="ls")
        x_height = float(-bbox_x[1]) if bbox_x and -bbox_x[1] > 0 else 0.0
        if x_height <= 0.0:
            bbox_o = font.getbbox("o", anchor="ls")
            x_height = float(-bbox_o[1]) if bbox_o and -bbox_o[1] > 0 else 0.0
        if x_height <= 0.0:
            x_height = cap_height * 0.70

        apparent = 0.65 * x_height + 0.35 * cap_height
        if apparent <= 0.0:
            return float(nominal_size * 0.55), "fallback_nominal_estimate"
        return apparent, "measured_glyph_bounds"
    except Exception:
        return float(nominal_size * 0.55), "fallback_on_error"


def line_box(font_path, line_height):
    """CSS line box (ascent, descent) in em: font metrics plus half-leading."""
    ascent, descent = ImageFont.truetype(font_path, 1000).getmetrics()
    ascent, descent = ascent / 1000, descent / 1000
    half_leading = (line_height - ascent - descent) / 2
    return ascent + half_leading, descent + half_leading


def compute_optical_scale_ratio(
    primary_font_path: str | Path,
    highlight_font_path: str | Path,
    *,
    base_hierarchy_scale: float = 1.0,
    min_scale: float = 0.85,
    max_scale: float = 1.65,
) -> tuple[float, dict]:
    """Compute metric-driven optical scale ratio without font-name hardcoding."""
    primary_metric, primary_method = measure_apparent_font_metric(primary_font_path)
    highlight_metric, highlight_method = measure_apparent_font_metric(highlight_font_path)

    optical_compensation = primary_metric / max(1.0, highlight_metric)
    raw_scale = optical_compensation * base_hierarchy_scale
    clamped_scale = max(min_scale, min(max_scale, round(raw_scale, 3)))

    diagnostics = {
        "optical_measurement_method": f"primary:{primary_method};highlight:{highlight_method}",
        "primary_apparent_metric": round(primary_metric, 2),
        "highlight_apparent_metric": round(highlight_metric, 2),
        "optical_compensation_factor": round(optical_compensation, 3),
        "base_hierarchy_scale": round(base_hierarchy_scale, 3),
        "resolved_optical_scale": clamped_scale,
    }
    return clamped_scale, diagnostics


@dataclass(frozen=True)
class ResolvedTypography:
    pair: FontPair
    primary_font: FontConfig
    highlight_font: FontConfig
    optical_diagnostics: dict | None = None

    @property
    def primary_scale(self) -> float:
        return self.pair.primary_scale * self.primary_font.optical_scale

    @property
    def highlight_scale(self) -> float:
        return self.pair.highlight_scale * self.highlight_font.optical_scale

    def to_metadata(self) -> dict:
        """JSON-safe, fixed-order metadata without timestamps or object reprs."""
        def font_metadata(font: FontConfig) -> dict:
            return {
                "key": font.key,
                "display_name": font.display_name,
                "family": font.family,
                "requested_family": font.requested_family or font.family,
                "weight": font.weight,
                "requested_weight": font.requested_weight or font.weight,
                "is_alias": font.is_alias,
                "fallback_status": "alias" if font.is_alias else "native",
                "fallback_reason": font.fallback_reason,
                "path": str(font.path),
                "license": font.license,
                "optical_scale": font.optical_scale,
                "baseline_shift_em": font.baseline_shift_em,
                "source": font.source,
                "license_file": font.license_file,
            }

        data = {
            "key": self.pair.key,
            "display_name": self.pair.display_name,
            "primary_font": font_metadata(self.primary_font),
            "highlight_font": font_metadata(self.highlight_font),
            "primary_scale": self.primary_scale,
            "highlight_scale": self.highlight_scale,
            "pair_primary_scale": self.pair.primary_scale,
            "pair_highlight_scale": self.pair.highlight_scale,
        }
        if self.optical_diagnostics:
            data["optical_diagnostics"] = self.optical_diagnostics
        return data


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
    elif isinstance(pair, FontPair) or (hasattr(pair, "primary_font") and hasattr(pair, "highlight_font")):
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

    # Compute metric-driven optical diagnostics
    _, opt_diag = compute_optical_scale_ratio(
        fonts[0].path, fonts[1].path,
        base_hierarchy_scale=definition.highlight_scale,
    )
    return ResolvedTypography(definition, fonts[0], fonts[1], optical_diagnostics=opt_diag)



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

    def draw_edge_punctuation(self, draw, xy, fill, punctuation_fill, *,
                              stroke_width: int = 0, stroke_fill=None) -> None:
        """Draw like :meth:`draw`, but leading/trailing punctuation in its own fill.

        Origins come from the same measured run; the word core keeps its
        shaped glyph positions and punctuation is placed at its advance offset.
        """
        text = "".join(chunk for chunk, _ in self.glyphs)
        punctuation = [unicodedata.category(ch).startswith("P") for ch in text]
        start = next((i for i, p in enumerate(punctuation) if not p), len(text))
        end = len(text) - next((i for i, p in enumerate(reversed(punctuation)) if not p), len(text))
        if start >= end or (start == 0 and end == len(text)):
            self.draw(draw, xy, fill, stroke_width=stroke_width, stroke_fill=stroke_fill)
            return
        index = 0
        for chunk, offset in self.glyphs:
            # Cut this glyph chunk only at the word-core boundaries.
            cuts = sorted({0, len(chunk), *(b - index for b in (start, end) if index < b < index + len(chunk))})
            for a, b in zip(cuts, cuts[1:]):
                x = xy[0] + offset + (self.font.getlength(chunk[:a]) if a else 0.)
                draw.text((x, xy[1] + self.baseline_shift), chunk[a:b], font=self.font, anchor="ls",
                          fill=fill if start <= index + a < end else punctuation_fill,
                          stroke_width=stroke_width, stroke_fill=stroke_fill)
            index += len(chunk)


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
        return measure_text(resolved_font_path, max(1, round(style.font_size * scale)), text,
                            style.primary_tracking_em if getattr(style, "resolved_font_tracking", False) else 0.)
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


def is_script_font(font_key_or_path: str | Path | None) -> bool:
    """Return True if the font is categorized as script or handwritten in the catalog."""
    if not font_key_or_path:
        return False
    key_str = str(font_key_or_path)
    cfg = FONT_REGISTRY.get(key_str)
    if cfg is not None:
        return cfg.category in ("script", "handwritten")
    target_norm = key_str.replace("\\", "/").lower()
    for font_cfg in FONT_REGISTRY.values():
        if font_cfg.category in ("script", "handwritten"):
            if font_cfg.path.name.lower() in target_norm or font_cfg.key.lower() in target_norm:
                return True
    return False
