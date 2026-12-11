"""Executes a sealed footage edit (``_3_creative.motion.footage_moves``) as
timed FFmpeg filters, one per output frame it touches.

``flash_filters`` act on the source picture before captions are overlaid;
``whip_filters`` on the finished frames, captions included.
"""
from __future__ import annotations


def _frames(cut: float, seconds_before: float, seconds_after: float, fps):
    """(offset in frames, enable window) of each output frame from
    ``seconds_before`` the cut to ``seconds_after`` it."""
    frame = 1 / float(fps)
    for k in range(-round(seconds_before / frame), round(seconds_after / frame) + 1):
        start = cut + k * frame - frame / 2
        if start + frame > 0:
            yield k, f"enable='between(t,{max(0., start):.6f},{start + frame - 1e-4:.6f})'"


def flash_filters(edit: dict | None, fps) -> list[str]:
    """Filters lifting the footage toward white on each flash's cut: ``lift``
    on the cut frame, easing out quadratically to nothing after ``seconds``."""
    filters = []
    for cut, seconds, lift in (edit or {}).get("flashes", ()):
        frames = max(1, round(seconds * float(fps)))
        for k, enable in _frames(cut, 0., seconds, fps):
            amount = lift * (1 - k / frames) ** 2
            if amount < .005:
                continue
            expression = f"val+(255-val)*{amount:.4f}"
            filters.append(f"lutrgb=r='{expression}':g='{expression}':b='{expression}':{enable}")
    return filters


def whip_filters(edit: dict | None, width: int, fps) -> str:
    """Filters blurring the finished frames around each whip's cut: a
    directional blur peaking on the cut frame, fading quadratically over
    ``half_seconds`` on each side. Empty without whips."""
    filters = []
    for cut, half, radius_ratio, angle in (edit or {}).get("whips", ()):
        frames = max(1, round(half * float(fps)))
        for k, enable in _frames(cut, half, half, fps):
            radius = radius_ratio * width * (1 - abs(k) / (frames + 1)) ** 2
            if radius >= 1:
                filters.append(f"dblur=angle={angle:g}:radius={radius:.1f}:{enable}")
    return ",".join(filters)
