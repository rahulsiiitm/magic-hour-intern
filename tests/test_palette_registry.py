from dataclasses import replace

import pytest

from magic_hour_subtitles._1_understanding.content_profile import (
    CameraMode,
    ContentStyleProfile,
    EditEnergy,
    Pace,
    ProfileTone,
    SpeakerMode,
)
from magic_hour_subtitles.core.contracts import ContentFormat
from magic_hour_subtitles._3_creative.semantics.creative_profile import VisualCharacter, VisualDensity
from magic_hour_subtitles.core.models import StyleConfig
from magic_hour_subtitles._3_creative.palette.palette_registry import (
    PaletteId,
    apply_profile_palette,
    resolve_profile_palette,
)
from magic_hour_subtitles.core.contracts import ContentCategory


def profile(**updates):
    base = ContentStyleProfile(
        primary_format=ContentFormat.TALKING_HEAD,
        category=ContentCategory.TALKING_HEAD,
        tone=ProfileTone.CALM,
        pace=Pace.MEDIUM,
        speaker_mode=SpeakerMode.SOLO,
        visual_density=VisualDensity.MEDIUM,
        visual_character=VisualCharacter.NEUTRAL,
        edit_energy=EditEnergy.LOW,
        camera_mode=CameraMode.TALKING_HEAD,
        confidence=0.8,
    )
    return replace(base, **updates)


@pytest.mark.parametrize(
    ("tone", "expected"),
    [
        (ProfileTone.VULNERABLE, PaletteId.HUMAN),
        (ProfileTone.REFLECTIVE, PaletteId.HUMAN),
        (ProfileTone.TECHNICAL, PaletteId.TECHNICAL),
        (ProfileTone.PLAYFUL, PaletteId.ENERGY),
        (ProfileTone.DRAMATIC, PaletteId.DRAMATIC),
    ],
)
def test_tone_selects_bounded_palette(tone, expected):
    assert resolve_profile_palette(profile(tone=tone)).palette_id is expected


def test_dark_visual_selects_warm_palette_for_neutral_tone():
    selection = resolve_profile_palette(
        profile(visual_character=VisualCharacter.DARK)
    )
    assert selection.palette_id is PaletteId.WARM
    assert selection.reason_codes == ("tone:calm", "visual:dark")


def test_palette_application_changes_only_color_roles():
    style = StyleConfig(font_size=72, editorial_scale=1.3)
    selection = resolve_profile_palette(profile(tone=ProfileTone.TECHNICAL))
    resolved = apply_profile_palette(style, selection)

    assert resolved.font_color == selection.primary
    assert resolved.highlight_color == selection.accent
    assert resolved.white_glow_color == selection.glow_rgb
    assert resolved.font_size == style.font_size
    assert resolved.editorial_scale == style.editorial_scale
