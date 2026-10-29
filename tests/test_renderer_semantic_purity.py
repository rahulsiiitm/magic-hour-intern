"""Test Layer 5 Renderer Semantic Purity.

Enforces that Layer 5 (SubtitleRenderer) NEVER inspects semantic properties
(such as word.is_important or style.creative_accent_roles) and only consumes
resolved rendering directives (resolved_color, resolved_glow_alpha).
"""

import unittest
from pathlib import Path
from PIL import Image
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import (
    FontRole,
    RenderedWord,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)


class TestRendererSemanticPurity(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(width=300, height=200, fps=30.0, duration=2.0)
        self.font_path = "assets/fonts/Montserrat/Montserrat-Regular.ttf"
        self.style = StyleConfig(
            caption_style_mode=CaptionStyleMode.DYNAMIC,
            font_path=self.font_path,
            font_size=24,
            font_color="#FFFFFF",
            highlight_color="#FFFF00",
            creative_accent_roles=("keyword",),
            white_glow_enabled=True,
            white_glow_alpha=50,
            white_glow_highlight_alpha=100,
        )
        self.renderer = SubtitleRenderer(self.video, self.style)

    def test_layer5_does_not_inspect_is_important_for_word_color(self):
        """A word marked is_important=True with FontRole.PRIMARY must NOT turn into highlight color."""
        # Unresolved color fallback: must use font_color (#FFFFFF), not highlight_color (#FFFF00)
        word = RenderedWord(
            text="HELLO",
            x=50,
            y=50,
            is_important=True,
            font_role=FontRole.PRIMARY,
            resolved_color=None,
        )
        state = SubtitleState(rendered_words=[word])
        img = self.renderer.render(state)

        # Inspect pixels: yellow is (255, 255, 0), white is (255, 255, 255)
        # Using Pillow get_flattened_data
        pixels = list(img.get_flattened_data())
        non_transparent = [p for p in pixels if p[3] > 0]

        has_yellow = any(p[0] > 200 and p[1] > 200 and p[2] < 50 for p in non_transparent)
        self.assertFalse(
            has_yellow,
            "Layer 5 illegally inspected is_important to tint word in highlight_color!",
        )

    def test_layer5_strictly_obeys_pre_resolved_color(self):
        """Layer 5 must obey pre-resolved color even when font_role is PRIMARY."""
        word = RenderedWord(
            text="HELLO",
            x=50,
            y=50,
            is_important=False,
            font_role=FontRole.PRIMARY,
            resolved_color="#00FFFF",  # Cyan
        )
        state = SubtitleState(rendered_words=[word])
        img = self.renderer.render(state)
        pixels = list(img.get_flattened_data())
        non_transparent = [p for p in pixels if p[3] > 0]

        has_cyan = any(p[0] < 50 and p[1] > 200 and p[2] > 200 for p in non_transparent)
        self.assertTrue(has_cyan, "Layer 5 failed to render pre-resolved cyan color!")


if __name__ == "__main__":
    unittest.main()
