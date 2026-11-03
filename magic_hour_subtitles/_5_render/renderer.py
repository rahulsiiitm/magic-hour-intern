"""Pillow-based subtitle renderer.

Renders each SubtitleState as a transparent RGBA PNG with thick outlines,
drop shadows, and optional word highlighting -- matching TikTok subtitle
quality.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import replace
from functools import partial

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from .._3_creative.style.style_behavior import resolve_style_behavior
from .._3_creative.style.renderer_style_defaults import resolve_style_fonts
from .._3_creative.typography.typography import measure_word, shadow_padding

from magic_hour_subtitles.core.models import (
    CaptionStyle,
    ExpressionType,
    FontRole,
    RenderedWord,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    """Convert ``#RRGGBB`` hex string to an RGBA tuple."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (r, g, b, alpha)


def _stretch_about(layer: Image.Image, x: int, factor: float) -> Image.Image:
    """``layer`` stretched horizontally by ``factor`` about column ``x``, same size."""
    box = layer.getbbox()
    if box is None:
        return layer
    piece = layer.crop(box)
    width = max(1, round(piece.width * factor))
    out = Image.new("RGBA", layer.size)
    out.paste(piece.resize((width, piece.height), Image.Resampling.LANCZOS),
              (round(x + (box[0] - x) * factor), box[1]))
    return out


class SubtitleRenderer:
    """Renders SubtitleState objects to transparent PNG images."""

    def __init__(self, video: VideoInfo, style: StyleConfig) -> None:
        self.video = video
        style = resolve_style_fonts(style)
        self.width = video.width
        self.height = video.height
        self.style = style
        self._caption_renderers: dict[str, SubtitleRenderer] = {}
        self.style_behavior = resolve_style_behavior(style)
        self.font = ImageFont.truetype(style.font_path, style.font_size)

        hl_size = style.highlight_size if style.highlight_size > 0 else style.font_size
        self.highlight_font = ImageFont.truetype(style.font_path, hl_size)
        self._has_highlight_size = style.highlight_size > 0
        self._scaled_fonts: dict[int, ImageFont.FreeTypeFont] = {}

        if style.editorial_font_path:
            try:
                self.editorial_font = ImageFont.truetype(
                    style.editorial_font_path,
                    style.font_size,
                )
            except Exception:
                if style.font_pair is not None:
                    raise
                self.editorial_font = self.font
        else:
            self.editorial_font = self.font
        self._scaled_editorial_fonts: dict[int, ImageFont.FreeTypeFont] = {}

        self.font_color = _hex_to_rgba(style.font_color)
        self.highlight_color = _hex_to_rgba(style.highlight_color)
        self.outline_color = _hex_to_rgba(style.outline_color)
        shadow_alpha = (
            style.shadow_alpha
            if style.shadow_alpha > 0
            else (140 if self.style_behavior.is_editorial else 160)
        )
        self.shadow_color = _hex_to_rgba(style.shadow_color, alpha=shadow_alpha)

    def render(self, state: SubtitleState) -> Image.Image:
        """Render a subtitle state to a transparent RGBA ``Image``."""
        stretched = [w for w in state.rendered_words if w.scale_x != 1.]
        if stretched:
            image = self.render(replace(state, rendered_words=[w for w in state.rendered_words if w.scale_x == 1.]))
            for word in stretched:
                layer = self.render(replace(state, rendered_words=[replace(word, scale_x=1.)],
                                            decoration_lines=(), background_color=None))
                image.alpha_composite(_stretch_about(layer, word.x, word.scale_x))
            return image
        if state.visual_style is not None and state.visual_style != self.style:
            # Cache the small set of caption treatments; use this same renderer
            # for measurement-compatible rasterization, not a second draw path.
            key = (repr(state.visual_style), state.visual_style.fill_texture)
            if key not in self._caption_renderers:
                if len(self._caption_renderers) >= 16:
                    self._caption_renderers.pop(next(iter(self._caption_renderers)))
                self._caption_renderers[key] = SubtitleRenderer(self.video, state.visual_style)
            return self._caption_renderers[key].render(replace(state, visual_style=None))
        background = _hex_to_rgba(state.background_color) if state.background_color else (0, 0, 0, 0)
        img = Image.new("RGBA", (self.width, self.height), background)
        self._draw_decorations(img, state)
        if not state.rendered_words:
            return img

        if self.style_behavior.is_dynamic:
            return self._render_dynamic(state, img)

        if self.style_behavior.is_polished and state.caption_style is not None:
            return self._render_polished(state, img)

        draw = ImageDraw.Draw(img)

        for rw in state.rendered_words:
            if state.caption_style is not None:
                fill = self._dynamic_fill(rw, state.caption_style)
                self._draw_dynamic_word(draw, rw, fill, state.caption_style)
            else:
                fill = self.highlight_color if rw.is_current else self.font_color
                self._draw_word(draw, rw, fill)

        return img

    def render_headline_layers(self, state: SubtitleState, headline_indices,
                               card_indices=(), front_outline=None) -> tuple[Image.Image, Image.Image]:
        """Finish all headline drawing on one RGBA layer; support is independent.

        Membership is sealed by planning. This executor does not select roles.
        All decorations belong to the headline; no glyph pass follows masking.
        ``card_indices`` words are drawn flat (no shadow, glow, outline or
        backplate) over their layer's other words, as type printed on a card.
        ``front_outline`` (width px, colour) adds a stroke-only copy of each
        headline card word to the front layer, so letters the person hides
        stay traced in front of them.
        """
        indices = set(headline_indices)
        card = set(card_indices)
        if any(i < 0 or i >= len(state.rendered_words) for i in indices | card):
            raise ValueError("Approved headline word index is outside the rendered state")
        if card:
            style = state.visual_style or self.style
            flat_style = replace(style, shadow_alpha=0, white_glow_enabled=False, black_glow_enabled=False,
                                 optical_core_glow_enabled=False, outline_width=0, backplate_enabled=False)

            def layer(members, decorations):
                image = self.render(replace(state, background_color=None if decorations else state.background_color,
                    decoration_lines=state.decoration_lines if decorations else (),
                    rendered_words=[w for i, w in enumerate(state.rendered_words)
                                    if i in members and i not in card]))
                flat = [w for i, w in enumerate(state.rendered_words) if i in members and i in card]
                if flat:
                    image.alpha_composite(self.render(replace(state, visual_style=flat_style,
                        background_color=None, decoration_lines=(), rendered_words=flat)))
                return image
            everything = set(range(len(state.rendered_words)))
            front = layer(everything - indices, False)
            ghosts = [state.rendered_words[i] for i in sorted(indices & card)]
            if front_outline and ghosts:
                width, color = front_outline
                plain = replace(state, visual_style=flat_style, background_color=None, decoration_lines=(),
                                rendered_words=ghosts)
                inner = np.asarray(self.render(plain))[..., 3].astype(np.int16)
                outer = np.asarray(self.render(replace(plain, visual_style=replace(
                    flat_style, outline_width=width, outline_alpha=255))))[..., 3].astype(np.int16)
                ring = Image.new("RGBA", front.size, _hex_to_rgba(color))
                ring.putalpha(Image.fromarray(np.clip(outer - inner, 0, 255).astype(np.uint8)))
                front = Image.alpha_composite(ring, front)
            return layer(indices, True), front
        headline = self.render(replace(state, background_color=None,
            rendered_words=[w for i,w in enumerate(state.rendered_words) if i in indices]))
        support = self.render(replace(state, decoration_lines=(),
            rendered_words=[w for i,w in enumerate(state.rendered_words) if i not in indices]))
        return headline, support

    def render_layers(self, state: SubtitleState) -> tuple[Image.Image, Image.Image]:
        """Rasterize approved support and glyphs separately for text blending.

        Uses the same measured dynamic draw path. This method never selects a
        blend mode or adapts styling; the compositor consumes resolved intent.
        """
        if state.visual_style is not None and state.visual_style != self.style:
            key = repr(state.visual_style)
            if key not in self._caption_renderers:
                if len(self._caption_renderers) >= 16:
                    self._caption_renderers.pop(next(iter(self._caption_renderers)))
                self._caption_renderers[key] = SubtitleRenderer(self.video, state.visual_style)
            return self._caption_renderers[key].render_layers(replace(state, visual_style=None))
        if not self.style_behavior.is_dynamic:
            raise ValueError("Text blending requires measured dynamic glyph states")
        background = _hex_to_rgba(state.background_color) if state.background_color else (0, 0, 0, 0)
        support = Image.new("RGBA", (self.width, self.height), background)
        self._draw_decorations(support, state)
        if any(word.resolved_blend_mode is not None for word in state.rendered_words):
            # Per-word intent: ordinary words render completely on the support
            # layer; difference words contribute their fill to the mask and
            # their soft shadow to the support layer, so an inverted word
            # keeps a dark edge on mid-grey video.
            blended = [word for word in state.rendered_words
                       if (word.resolved_blend_mode or self.style.text_blend_mode) == "difference"]
            ordinary = [word for word in state.rendered_words if word not in blended]
            support = self._render_dynamic(replace(state, rendered_words=ordinary), support)
            under, glyphs = self._render_dynamic(replace(state, rendered_words=blended),
                                            Image.new("RGBA", support.size), separate_layers=True)
            support.alpha_composite(under)
            return support, glyphs
        return self._render_dynamic(state, support, separate_layers=True)

    def _draw_decorations(self, image, state):
        if not state.decoration_lines:
            return
        layer = Image.new("RGBA", image.size)
        draw = ImageDraw.Draw(layer)
        for line in state.decoration_lines:
            draw.line((line.x1, line.y, line.x2, line.y),
                      fill=_hex_to_rgba(line.color, round(255*line.opacity)), width=line.thickness)
        image.alpha_composite(layer)

    def _render_dynamic(self, state: SubtitleState, img: Image.Image, *, separate_layers=False):
        """Shared measured runs, whole-word script shaping, and shadow-only contrast."""
        from math import floor, ceil
        runs = []
        for word in state.rendered_words:
            if not word.text or word.opacity <= 0:
                continue
            run = measure_word(self.style, word.text, word.font_role, word.scale, word.resolved_font_path)
            # Slot centers are fixed, including left/right script overhangs.
            x = word.x - (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2
            y = word.y + getattr(word, "y_offset", 0)
            if word.visible_characters is not None:
                # Compute x from the complete word before drawing its prefix.
                # This preserves kerning-aware slot placement during typing.
                run = measure_word(self.style, word.text[:word.visible_characters],
                                   word.font_role, word.scale, word.resolved_font_path)
            runs.append((word, run, x, y))
        if not runs:
            return (img, Image.new("RGBA", img.size)) if separate_layers else img
        ink_left = floor(min(x + r.bbox[0] for w, r, x, y in runs))
        ink_top = floor(min(y + r.bbox[1] for w, r, x, y in runs))
        ink_right = ceil(max(x + r.bbox[2] for w, r, x, y in runs))
        ink_bottom = ceil(max(y + r.bbox[3] for w, r, x, y in runs))
        pad = shadow_padding(self.style)
        left, top = ink_left - pad, ink_top - pad
        right, bottom = ink_right + pad, ink_bottom + pad

        if getattr(self.style, "backplate_enabled", False):
            plate_pad = round(
                self.style.font_size * self.style.backplate_padding_ratio
            )
            radius = round(
                self.style.font_size * self.style.backplate_radius_ratio
            )
            plate_color = _hex_to_rgba(
                self.style.backplate_color,
                self.style.backplate_alpha,
            )
            ImageDraw.Draw(img).rounded_rectangle(
                (
                    max(0, ink_left - plate_pad),
                    max(0, ink_top - plate_pad),
                    min(self.width, ink_right + plate_pad),
                    min(self.height, ink_bottom + plate_pad),
                ),
                radius=max(0, radius),
                fill=plate_color,
            )
        shadow = Image.new("RGBA", (max(1, right - left), max(1, bottom - top)))
        draw = ImageDraw.Draw(shadow)
        for word, run, x, y in runs:
            offset = self.style.shadow_offset
            run.draw(draw, (x - left + offset, y - top + offset),
                     (0, 0, 0, round(self.style.shadow_alpha * word.opacity)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(self.style.shadow_blur))

        # A blur also spreads the RGB of fully transparent pixels. In CSS mode
        # the transparent canvas carries the glow's own color, so a white bloom
        # stays white at its edges instead of fading through gray.
        css_layers = self.style.shadow_under_glow

        def white_glow():
            glow = Image.new("RGBA", shadow.size,
                             (*self.style.white_glow_color, 0) if css_layers else 0)
            glow_draw = ImageDraw.Draw(glow)
            for word, run, x, y in runs:
                if getattr(word, "resolved_glow_alpha", None) is not None:
                    alpha = word.resolved_glow_alpha
                elif word.font_role in (FontRole.HIGHLIGHT, FontRole.NUMERIC):
                    alpha = self.style.white_glow_highlight_alpha
                else:
                    alpha = self.style.white_glow_alpha
                run.draw(
                    glow_draw,
                    (x - left, y - top),
                    (*self.style.white_glow_color, round(alpha * word.opacity)),
                )
            glow_blur = max(1.0, round(self.style.font_size * self.style.white_glow_blur_ratio, 2))
            glow = glow.filter(ImageFilter.GaussianBlur(glow_blur))
            img.alpha_composite(glow, (left, top))

        # Centered black glow: explicitly configured from Layer 3 styling directives
        def black_glow():
            black_glow = Image.new("RGBA", shadow.size,
                                   (*self.style.black_glow_color, 0) if css_layers else 0)
            bg_draw = ImageDraw.Draw(black_glow)
            bg_alpha_base = getattr(self.style, "black_glow_alpha", 215)
            bg_blur_ratio = getattr(self.style, "black_glow_blur_ratio", 0.08)
            for word, run, x, y in runs:
                bg_alpha = round(bg_alpha_base * word.opacity)
                run.draw(bg_draw, (x - left, y - top), (*self.style.black_glow_color, bg_alpha))
            bg_blur = max(1.5, round(self.style.font_size * bg_blur_ratio, 2))
            black_glow = black_glow.filter(ImageFilter.GaussianBlur(bg_blur))
            img.alpha_composite(black_glow, (left, top))

        white_enabled = getattr(self.style, "white_glow_enabled", False)
        black_enabled = getattr(self.style, "black_glow_enabled", True)
        if self.style.shadow_under_glow:
            # CSS text-shadow order: drop shade, dark glow, then color bloom.
            img.alpha_composite(shadow, (left, top))
            if black_enabled:
                black_glow()
            if white_enabled:
                white_glow()
        else:
            if white_enabled:
                white_glow()
            if black_enabled:
                black_glow()

        # Optical core glow: explicitly configured from Layer 3 edge treatment directives
        core_glow_enabled = getattr(self.style, "optical_core_glow_enabled", None)
        if core_glow_enabled is None:
            core_glow_enabled = (getattr(self.style, "outline_width", 5) == 0 or getattr(self.style, "outline_alpha", 255) == 0)

        if core_glow_enabled:
            core_glow = Image.new("RGBA", shadow.size)
            core_draw = ImageDraw.Draw(core_glow)
            core_alpha_base = getattr(self.style, "optical_core_glow_alpha", 220)
            core_blur_ratio = getattr(self.style, "optical_core_glow_blur_ratio", 0.035)
            for word, run, x, y in runs:
                core_alpha = round(core_alpha_base * word.opacity)
                run.draw(core_draw, (x - left, y - top), (0, 0, 0, core_alpha))
            core_blur = max(1.0, round(self.style.font_size * core_blur_ratio, 2))
            core_glow = core_glow.filter(ImageFilter.GaussianBlur(core_blur))
            img.alpha_composite(core_glow, (left, top))

        if not self.style.shadow_under_glow:
            img.alpha_composite(shadow, (left, top))
        layer = Image.new("RGBA", shadow.size)
        draw = ImageDraw.Draw(layer)
        for word, run, x, y in runs:
            if getattr(word, "resolved_color", None) is not None:
                color = _hex_to_rgba(word.resolved_color)
            else:
                color = (
                    self.highlight_color
                    if word.font_role in (FontRole.HIGHLIGHT, FontRole.NUMERIC)
                    else self.font_color
                )
            if separate_layers and self.style.outline_width > 0 and self.style.outline_alpha > 0:
                # Ordinary support stays outside the blended fill mask.
                run.draw(ImageDraw.Draw(img), (x, y), (0, 0, 0, 0),
                         stroke_width=self.style.outline_width + word.resolved_weight_boost,
                         stroke_fill=(*self.outline_color[:3], round((word.resolved_edge_alpha
                             if word.resolved_edge_alpha is not None else self.style.outline_alpha) * word.opacity)))
            if (not separate_layers and word.resolved_edge_alpha is not None and word.resolved_weight_boost and self.style.outline_width > 0
                    and self.style.outline_alpha > 0):
                # Execute the edge outside the already resolved heavier fill;
                # a weight boost must not replace a requested dark outline.
                run.draw(draw, (x - left, y - top),
                         (*color[:3], round(255 * word.opacity)),
                         stroke_width=word.resolved_weight_boost + self.style.outline_width,
                         stroke_fill=(*self.outline_color[:3], round(word.resolved_edge_alpha * word.opacity)))
            glyph_draw = run.draw
            if (self.style.neutral_accent_punctuation and not separate_layers
                    and color[:3] != self.font_color[:3]):
                # Accent color belongs to the word, not its punctuation.
                glyph_draw = partial(run.draw_edge_punctuation,
                                     punctuation_fill=(*self.font_color[:3], round(255 * word.opacity)))
            glyph_draw(
                draw,
                (x - left, y - top),
                (*color[:3], round(255 * word.opacity)),
                stroke_width=(word.resolved_weight_boost if separate_layers else (word.resolved_weight_boost if word.resolved_edge_alpha is not None and word.resolved_weight_boost
                              and self.style.outline_alpha > 0 and self.style.outline_width > 0
                              else max(0, self.style.outline_width, word.resolved_weight_boost))),
                stroke_fill=(
                    (*color[:3], round(255 * word.opacity))
                    if word.resolved_weight_boost
                    else (*self.outline_color[:3], round(self.style.outline_alpha * word.opacity))
                ),
            )
        if self.style.fill_texture is not None:
            layer = self._textured(layer, left, top)
        if separate_layers:
            glyphs = Image.new("RGBA", img.size)
            glyphs.alpha_composite(layer, (left, top))
            return img, glyphs
        img.alpha_composite(layer, (left, top))
        return img

    def _textured(self, layer: Image.Image, left: int, top: int) -> Image.Image:
        """Blend ``fill_texture``'s colour into the fill by a cloudy frame-fixed mask."""
        if getattr(self, "_texture", None) is None:
            rng = np.random.default_rng(7)
            cloud = np.zeros((self.height, self.width), np.float32)
            for cells, weight in ((5, .55), (14, .3), (40, .15)):
                grid = rng.random((cells, max(2, round(cells * self.width / self.height)))).astype(np.float32)
                cloud += weight * np.asarray(Image.fromarray(grid).resize((self.width, self.height),
                                                                          Image.Resampling.BICUBIC))
            self._texture = np.clip((cloud - .4) * 2.2, 0, 1)
        color, strength = self.style.fill_texture
        rgba = np.asarray(layer, np.float32).copy()
        mask = np.zeros(rgba.shape[:2], np.float32)
        y0, x0 = max(0, top), max(0, left)
        y1, x1 = min(self.height, top + rgba.shape[0]), min(self.width, left + rgba.shape[1])
        if y1 > y0 and x1 > x0:
            mask[y0 - top:y1 - top, x0 - left:x1 - left] = self._texture[y0:y1, x0:x1] * strength
        tint = np.array(_hex_to_rgba(color)[:3], np.float32)
        rgba[..., :3] = rgba[..., :3] * (1 - mask[..., None]) + tint * mask[..., None]
        return Image.fromarray(rgba.round().astype(np.uint8), "RGBA")

    def _render_polished(self, state: SubtitleState, img: Image.Image) -> Image.Image:
        """Baseline-anchored glyphs with a cropped, softly blurred shadow."""
        glyphs = []
        for word in state.rendered_words:
            if not word.text:
                continue
            editorial = word.font_role is FontRole.HIGHLIGHT
            cache = self._scaled_editorial_fonts if editorial else self._scaled_fonts
            size = max(1, round(self.style.font_size * word.scale))
            if size not in cache:
                path = self.style.editorial_font_path if editorial else self.style.font_path
                cache[size] = ImageFont.truetype(path or self.style.font_path, size)
            font = cache[size]
            box = font.getbbox(word.text, anchor="ls")
            x = word.x - (box[0] + box[2]) / 2
            glyphs.append((word, font, x, box))
        if not glyphs:
            return img
        pad = self.style.outline_width + self.style.shadow_offset + int(self.style.shadow_blur * 3) + 2
        left = int(min(x + box[0] for w, f, x, box in glyphs)) - pad
        top = min(w.y + box[1] for w, f, x, box in glyphs) - pad
        right = int(max(x + box[2] for w, f, x, box in glyphs)) + pad + 1
        bottom = max(w.y + box[3] for w, f, x, box in glyphs) + pad + 1
        shadow = Image.new("RGBA", (right - left, bottom - top))
        shadow_draw = ImageDraw.Draw(shadow)
        for word, font, x, _box in glyphs:
            so = self.style.shadow_offset
            color = (*self.shadow_color[:3], round(self.style.shadow_alpha * word.opacity))
            shadow_draw.text((x - left + so, word.y - top + so), word.text,
                             font=font, anchor="ls", fill=color,
                             stroke_width=self.style.outline_width, stroke_fill=color)
        shadow = shadow.filter(ImageFilter.GaussianBlur(self.style.shadow_blur))
        img.alpha_composite(shadow, (left, top))
        # Composite the text over its shadow, rather than replacing alpha pixels.
        text_layer = Image.new("RGBA", shadow.size)
        draw = ImageDraw.Draw(text_layer)
        for word, font, x, _box in glyphs:
            alpha = round(255 * word.opacity)
            draw.text((x - left, word.y - top), word.text, font=font, anchor="ls",
                      fill=(*self.font_color[:3], alpha),
                      stroke_width=self.style.outline_width,
                      stroke_fill=(*self.outline_color[:3], alpha))
        img.alpha_composite(text_layer, (left, top))
        return img

    def render_to_file(self, state: SubtitleState, path: Path) -> Path:
        """Render a subtitle state and save as PNG."""
        img = self.render(state)
        img.save(str(path), "PNG")
        return path

    def _draw_word(
        self,
        draw: ImageDraw.ImageDraw,
        rw: RenderedWord,
        fill: tuple[int, int, int, int],
    ) -> None:
        x, y = rw.x, rw.y
        text = rw.text
        ow = self.style.outline_width
        so = self.style.shadow_offset

        use_big = rw.is_current and self._has_highlight_size
        font = self.highlight_font if use_big else self.font

        if use_big:
            # Use font design metrics (ascent+descent) for accurate centering
            normal_asc, normal_desc = self.font.getmetrics()
            big_asc, big_desc = self.highlight_font.getmetrics()
            normal_total = normal_asc + normal_desc
            big_total = big_asc + big_desc

            # Shift up by half the height difference so it's vertically centred
            y = y - (big_total - normal_total) // 2

            # Horizontally center the larger glyph over the normal position
            normal_w = self.font.getlength(text)
            big_w = self.highlight_font.getlength(text)
            x = x - int((big_w - normal_w) / 2)

        # Shadow pass (offset, semi-transparent)
        if so > 0:
            draw.text(
                (x + so, y + so),
                text,
                font=font,
                fill=self.shadow_color,
                stroke_width=ow,
                stroke_fill=self.shadow_color,
            )

        # Main text with thick outline
        draw.text(
            (x, y),
            text,
            font=font,
            fill=fill,
            stroke_width=ow,
            stroke_fill=self.outline_color,
        )

    def _dynamic_fill(
        self,
        word: RenderedWord,
        caption_style: CaptionStyle,
    ) -> tuple[int, int, int, int]:
        if self.style_behavior.is_editorial:
            return self.font_color

        if word.is_current:
            color = caption_style.active_color
        elif word.expression in {
            ExpressionType.TONE_TRIGGER,
            ExpressionType.QUESTION_CUE,
        }:
            color = caption_style.active_color
        elif word.is_important:
            color = caption_style.keyword_color
        else:
            color = caption_style.font_color
        return _hex_to_rgba(color)

    def _draw_dynamic_word(
        self,
        draw: ImageDraw.ImageDraw,
        word: RenderedWord,
        fill: tuple[int, int, int, int],
        caption_style: CaptionStyle,
    ) -> None:
        if word.font_role == FontRole.HIGHLIGHT and self.editorial_font:
            base_font = self.editorial_font
            font_cache = self._scaled_editorial_fonts
            font_path = self.style.editorial_font_path or self.style.font_path
        else:
            base_font = self.font
            font_cache = self._scaled_fonts
            font_path = self.style.font_path

        size = max(1, int(round(self.style.font_size * word.scale)))
        if size not in font_cache:
            try:
                font_cache[size] = ImageFont.truetype(font_path, size)
            except Exception:
                font_cache[size] = self.font
        font = font_cache[size]

        normal_width = base_font.getlength(word.text)
        scaled_width = font.getlength(word.text)
        normal_total = sum(base_font.getmetrics())
        scaled_total = sum(font.getmetrics())
        x = word.x - int((scaled_width - normal_width) / 2)
        y = word.y - (scaled_total - normal_total) // 2 + word.y_offset

        if self.style_behavior.is_editorial:
            outline_width = self.style.outline_width
        else:
            outline_width = max(
                0,
                self.style.outline_width + caption_style.outline_width_delta,
            )
            if self.height > self.width:
                portrait_outline_cap = max(
                    2,
                    min(5, int(round(self.style.font_size * 0.12))),
                )
                outline_width = min(outline_width, portrait_outline_cap)

        if self.style.shadow_offset > 0:
            draw.text(
                (x + self.style.shadow_offset, y + self.style.shadow_offset),
                word.text,
                font=font,
                fill=self.shadow_color,
                stroke_width=outline_width,
                stroke_fill=self.shadow_color,
            )

        draw.text(
            (x, y),
            word.text,
            font=font,
            fill=fill,
            stroke_width=outline_width,
            stroke_fill=self.outline_color,
        )
