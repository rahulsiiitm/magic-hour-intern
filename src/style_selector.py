"""Deterministic bridge from content categories to existing style profiles."""

from __future__ import annotations

from .style_profiles import ContentCategory, StyleProfile, resolve_style_profile


class StyleSelector:
    """Resolve one category without embedding category logic downstream."""

    def select(self, category: ContentCategory | str) -> StyleProfile:
        return resolve_style_profile(category)


STYLE_SELECTOR = StyleSelector()
