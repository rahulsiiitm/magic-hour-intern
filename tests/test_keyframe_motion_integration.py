"""Keyframe motion integration: placement reservation, experimental template and pipeline hook."""
from __future__ import annotations

from fractions import Fraction

import pytest

from src._3_creative.motion.keyframe_motion import motion_extent, resolve_motion_preset
from src._3_creative.placement.placement import PlacementPlanner
from src._3_creative.style.template_registry import EXPERIMENTAL_TEMPLATE_IDS, TEMPLATE_CATALOG
from src._4_layout.keyframe_sampling import animate_caption_states, export_frame_owners
from src.core.models import (Caption, CaptionPlan, CaptionStyle, LayoutConfig, RenderedWord,
                             SubtitleState, Tone, VideoInfo, Word)


def _context(side="right"):
    return dict(side=side, pocket_left=700, pocket_right=1200, line=500, safe_left=40, safe_right=1240,
                safe_top=40, safe_bottom=680, fallback_band=(520, 660), emergency_band=(400, 680),
                frames=[], start=0., end=1.)


def test_placement_reserves_motion_padding_around_the_text_box():
    video, layout = VideoInfo(1280, 720, 30, 10), LayoutConfig()
    plain = PlacementPlanner(video, layout, face_side_only=True)
    padded = PlacementPlanner(video, layout, face_side_only=True,
                              motion_padding=lambda w, h: (10, 6, 10, 20))
    base = plain.face_side_candidate(_context(), (300, 80))
    text = padded.face_side_candidate(_context(), (300, 80))
    assert (text.width, text.height) == (300, 80)
    # The reserved box hugs the face pocket; the text sits inside its padding.
    assert text.x == base.x + 10  # Right of a face: the reserved box hugs the pocket edge.
    assert text.y == round(500 - (80 + 6 + 20) / 2) + 6
    # A block that fits only without its motion is rejected with padding.
    tight = dict(_context(), safe_bottom=base.y + 80 + 5)
    assert plain.face_side_candidate(tight, (300, 80)) is not None
    assert padded.face_side_candidate(tight, (300, 80)) is None
    # The degraded band always exports, dropping the reservation and saying so.
    band = dict(_context(), emergency_band=(500, 590), safe_bottom=590)
    degraded = padded.face_side_candidate(band, (300, 80), fallback=True, degraded=True)
    assert degraded is not None and padded.motion_reserve_dropped
    with pytest.raises(ValueError):
        PlacementPlanner(video, layout, motion_padding=lambda w, h: (0, 0, 0, 0))


def test_motion_padding_covers_the_template_preset():
    extent = motion_extent(resolve_motion_preset("kinetic_punch"))
    left, top, right, bottom = extent.padding(400, 90, em_px=80)
    assert extent.max_scale == pytest.approx(1.12, abs=1e-3)
    assert left == right == 25 and top == bottom == 12


def test_experimental_template_is_redline_plus_keyframe_motion_only():
    template_id = "redline_keyframe_motion"
    assert template_id in EXPERIMENTAL_TEMPLATE_IDS
    experiment, redline = TEMPLATE_CATALOG[template_id], TEMPLATE_CATALOG["redline_kinetic"]
    assert experiment.keyframe_motion == "kinetic_punch"
    # Only experiments carry keyframe motion; launch templates keep their layout reveal.
    assert all(spec.keyframe_motion is None for key, spec in TEMPLATE_CATALOG.items()
               if key not in EXPERIMENTAL_TEMPLATE_IDS)
    from dataclasses import fields
    differing = {f.name for f in fields(redline) if getattr(redline, f.name) != getattr(experiment, f.name)}
    assert differing == {"template_id", "version", "keyframe_motion"}


def _plan(words):
    timed = [Word(text=t, start=s, end=e, aligned_start=s, aligned_end=e) for t, s, e in words]
    return CaptionPlan(caption=Caption(words=timed), tone=Tone.NEUTRAL, keyword_indices=(1,),
                       style=CaptionStyle(font_color="#FFFFFF", active_color="#FFFFFF", keyword_color="#FFFFFF"),
                       primary_span=(1,))


def test_pipeline_hook_reanimates_layout_states_with_their_onsets():
    plan = _plan((("full", 1.0, 1.3), ("throttle", 1.3, 2.0)))
    full, throttle = RenderedWord("FULL", 300, 500), RenderedWord("THROTTLE", 520, 500, scale=1.2)
    layout_states = [
        SubtitleState(rendered_words=[full], start=1.0, end=1.0133),
        SubtitleState(rendered_words=[full], start=1.0133, end=1.3),
        SubtitleState(rendered_words=[full, throttle], start=1.3, end=2.4),
    ]
    rate = Fraction(30)
    states, diagnostics = animate_caption_states(layout_states, [plan], "kinetic_punch", rate=rate,
                                                 video_duration=3.0, font_size=72)
    assert diagnostics["preset_id"] == "kinetic_punch" and diagnostics["layout_states"] == 3
    assert states[0].start == 1.0  # Caption grouping by start time still holds.
    _, before = export_frame_owners(layout_states, rate, 3.0)
    timeline, after = export_frame_owners(states, rate, 3.0)
    onset = lambda owners, text, tl: next(k for k, o in enumerate(owners)  # noqa: E731
                                          if o is not None and text in {w.text for w in tl[o].rendered_words})
    assert onset(after, "THROTTLE", timeline) == onset(before, "THROTTLE", layout_states)
    assert max(w.scale for s in states for w in s.rendered_words if w.text == "THROTTLE") > 1.2  # Accent pops.


def test_adjacent_captions_never_leave_a_blank_in_the_onset_frame():
    # Measured on the ASUS clip: a caption starting 0.05 frame after the previous
    # one ended got a blank stream entry in its onset window and appeared late.
    rate = Fraction(30000, 1001)
    first = _plan((("it's", 1.0, 1.4), ("fast", 1.4, 4.17)))
    second = _plan((("double", 4.172, 4.6), ("16", 4.6, 5.2)))
    a, b = RenderedWord("IT'S", 300, 500), RenderedWord("FAST", 420, 500)
    c, d = RenderedWord("DOUBLE", 300, 500), RenderedWord("16", 480, 500)
    layout_states = [SubtitleState(rendered_words=[a], start=1.0, end=1.4),
                     SubtitleState(rendered_words=[a, b], start=1.4, end=4.172),
                     SubtitleState(rendered_words=[c], start=4.172, end=4.6),
                     SubtitleState(rendered_words=[c, d], start=4.6, end=5.5)]
    states, _ = animate_caption_states(layout_states, [first, second], "kinetic_punch", rate=rate,
                                       video_duration=6.0, font_size=72)
    timeline, owners = export_frame_owners(states, rate, 6.0)
    _, legacy = export_frame_owners(layout_states, rate, 6.0)
    onset = lambda owners, tl: next(k for k, o in enumerate(owners)  # noqa: E731
                                    if o is not None and "DOUBLE" in {w.text for w in tl[o].rendered_words})
    assert onset(owners, timeline) == onset(legacy, layout_states)
    assert None not in owners[30:onset(owners, timeline) + 5]
