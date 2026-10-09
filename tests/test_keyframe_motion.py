"""Keyframe motion: easing, recipes, serialization and frame-exact sampling."""
from __future__ import annotations

import json
from fractions import Fraction

import pytest

# Style first: importing the motion package cold hits a pre-existing
# style <-> motion_style_plan import cycle (tests/test_motion_style_plan.py
# fails alone for the same reason).
import src._3_creative.style  # noqa: F401
from src.core.models import Caption, CaptionPlan, CaptionStyle, RenderedWord, Tone, Word
from src._3_creative.motion.keyframe_motion import (
    EASINGS,
    KeyframeMotionPlan,
    MOTION_PRESETS,
    build_effect,
    fade_in,
    pop_in,
    resolve_motion_preset,
    rise_in,
    validate_keyframe_motion_plan,
)
from src._4_layout.keyframe_sampling import (
    MotionEnvelope,
    animated_caption_from_snapshot,
    animated_caption_from_states,
    build_frame_timeline,
    evaluate_word_channels,
    export_frame_index,
    export_frame_owners,
    frame_range,
    sample_keyframe_states,
)
from src._0_media.ffmpeg import exact_frame_rate
from src.core.models import SubtitleState

# The six delivery rates, as exact rationals.
FRAME_RATES = [Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30),
               Fraction(30000, 1001), Fraction(60)]


def _caption_plan(words, primary=()):
    timed = [Word(text=text, start=s, end=e, aligned_start=s, aligned_end=e) for text, s, e in words]
    return CaptionPlan(caption=Caption(words=timed), tone=Tone.NEUTRAL, keyword_indices=primary,
                       style=CaptionStyle(font_color="#FFFFFF", active_color="#FFFFFF",
                                          keyword_color="#FFFFFF"),
                       primary_span=primary)


def _caption(words=(("never", 1.00, 1.30), ("give", 1.31, 1.52), ("up", 1.60, 2.20)),
             primary=(2,), rows=(500, 500, 560)):
    plan = _caption_plan(words, primary)
    snapshot = [(i, RenderedWord(text=w.text, x=200 + 150 * i, y=rows[i], scale=1.2 if i in primary else 1.0))
                for i, w in enumerate(plan.caption.words)]
    return animated_caption_from_snapshot(plan, snapshot, font_size=60)


def _frame_state(states, k, fps):
    # The export shows a state on frames round(start * fps) .. round(end * fps) - 1.
    covering = [s for s in states if round(s.start * fps) <= k < round(s.end * fps)]
    assert len(covering) <= 1
    return covering[0] if covering else None


def test_easing_endpoints_and_reference_values():
    for curve in EASINGS.values():
        assert curve(0.0) == 0.0 and curve(1.0) == 1.0
    assert EASINGS["ease"](0.5) == pytest.approx(0.8024033877399112, abs=1e-6)
    assert EASINGS["quad_out"](0.5) == 0.75
    assert EASINGS["steps_2"](0.49) == 0.0 and EASINGS["steps_2"](0.5) == 0.5


def test_every_recipe_and_preset_validates_and_settles_at_rest():
    for effect_id in ("fade_in", "rise_in", "slide_in", "scale_in", "pop_in", "settle_in",
                      "glitch_in", "jitter", "typewriter", "bob"):
        track = build_effect(effect_id, "word")
        assert validate_keyframe_motion_plan(KeyframeMotionPlan((track,))) == [], effect_id
    for preset_id in MOTION_PRESETS:
        assert validate_keyframe_motion_plan(resolve_motion_preset(preset_id)) == []


def test_validation_rejects_non_resting_end_and_bad_duration():
    bad = KeyframeMotionPlan((fade_in("word", duration_s=0.01),))
    assert any("duration" in e for e in validate_keyframe_motion_plan(bad))
    track = rise_in("word")
    frozen = track.keyframes[0]
    stuck = KeyframeMotionPlan((type(track)(track.effect_id, "word",
                                            (frozen, type(frozen)(1.0, frozen.values))),),)
    assert any("settle at rest" in e for e in validate_keyframe_motion_plan(stuck))


def test_serialization_round_trip_is_canonical():
    plan = resolve_motion_preset("line_rise_typewriter")
    data = json.loads(plan.canonical_json())
    restored = KeyframeMotionPlan.from_dict(data)
    assert restored == plan
    assert restored.canonical_json() == plan.canonical_json()
    with pytest.raises(ValueError):
        KeyframeMotionPlan.from_dict({**data, "schema_version": "keyframe-motion.v999"})


def test_channels_compose_instead_of_replacing():
    caption = _caption()
    plan = KeyframeMotionPlan((fade_in("word", duration_s=0.2), pop_in("word", amount=0.2, duration_s=0.2)))
    mid = evaluate_word_channels(plan, caption, 0, caption.reveal_times[0] + 0.08)
    assert 0 < mid["opacity"] < 1 and mid["scale"] > 1


@pytest.mark.parametrize("probed, exact", [
    (23.976023976, Fraction(24000, 1001)), (23.976, Fraction(24000, 1001)), (24.0, Fraction(24)),
    (25.0, Fraction(25)), (29.97, Fraction(30000, 1001)), (30.0, Fraction(30)),
    (59.94, Fraction(60000, 1001)), (60.0, Fraction(60)), (23.16, Fraction(579, 25)),
    (23.98, Fraction(24000, 1001))])
def test_probed_rates_resolve_to_exact_rationals(probed, exact):
    assert exact_frame_rate(probed) == exact


@pytest.mark.parametrize("fps", FRAME_RATES)
@pytest.mark.parametrize("preset", sorted(MOTION_PRESETS))
def test_states_are_frame_aligned_and_speech_synced(fps, preset):
    caption = _caption()
    states, diagnostics = sample_keyframe_states([caption], resolve_motion_preset(preset), fps)
    frames = frame_range(caption.start, caption.end, fps)
    assert diagnostics["frames"] == len(frames)
    for state in states:
        # Boundaries sit on frame timestamps, half a frame from the rounding tie.
        for edge in (state.start, state.end):
            assert abs(edge * fps - round(edge * fps)) < 1e-6
    for k in frames:
        state = _frame_state(states, k, fps)
        assert state is not None
        shown = {w.text for w in state.rendered_words}
        # A word appears on exactly the frame the export gives its reveal time.
        expected = {w.text for w, r in zip(caption.words, caption.reveal_times)
                    if export_frame_index(r, fps) <= k}
        assert shown == expected
    assert _frame_state(states, frames.start - 1, fps) is None
    assert _frame_state(states, frames.stop, fps) is None


@pytest.mark.parametrize("fps", FRAME_RATES)
def test_every_word_animation_has_the_same_frame_shape(fps):
    # Motion clocks start on the onset frame, so sub-frame onset phase never
    # changes what a word's entrance looks like.
    words = (("a", 1.000, 1.4), ("b", 1.413, 1.8), ("c", 1.826, 2.2), ("d", 2.239, 2.8))
    caption = _caption(words=words, primary=(), rows=(500,) * 4)
    plan = KeyframeMotionPlan((rise_in("word", distance_em=0.3, from_opacity=0.65, duration_s=0.3),))
    states, _ = sample_keyframe_states([caption], plan, fps)
    shapes = []
    for i, rest in enumerate(caption.words):
        onset = export_frame_index(caption.reveal_times[i], fps)
        shape = []
        for k in range(onset, onset + 4):
            word = next(w for w in _frame_state(states, k, fps).rendered_words if w.text == rest.text)
            shape.append((word.y_offset, word.opacity))
        shapes.append(shape)
    assert all(shape == shapes[0] for shape in shapes)


def test_rest_frame_equals_layout_geometry():
    caption = _caption()
    states, diagnostics = sample_keyframe_states([caption], resolve_motion_preset("line_rise_typewriter"), 30)
    final = states[-1].rendered_words
    for rest, word in zip(caption.words, final):
        assert (word.x, word.y, word.y_offset, word.scale, word.opacity, word.visible_characters) == (
            rest.x, rest.y, rest.y_offset, rest.scale, rest.opacity, None)
    assert diagnostics["max_abs_dy_px"] > 0  # The rise actually moved.


def test_typewriter_reveals_characters_across_narration_window():
    caption = _caption(words=(("speed", 1.0, 1.8), ("wins", 1.8, 2.4)), primary=(), rows=(500, 500))
    plan = KeyframeMotionPlan((build_effect("typewriter", "word"),))
    states, _ = sample_keyframe_states([caption], plan, 30)
    counts = [s.rendered_words[0].visible_characters for s in states]
    assert counts[0] == 1 and None in counts
    shown = [c for c in counts if c is not None]
    assert shown == sorted(shown)


def test_numbers_and_emphasis_words_are_never_partially_shown():
    # Visual review: typed numbers and accents were unreadable on their onset.
    caption = _caption(words=(("only", 1.0, 1.4), ("5G", 1.4, 1.9), ("speed", 1.9, 2.6)),
                       primary=(2,), rows=(500, 500, 500))
    plan = KeyframeMotionPlan((build_effect("typewriter", "word"),))
    states, _ = sample_keyframe_states([caption], plan, 30)
    typed = {w.text for s in states for w in s.rendered_words if w.visible_characters is not None}
    assert typed == {"only"}


def test_motion_extent_bounds_overshooting_easing_before_placement():
    from src._3_creative.motion.keyframe_motion import motion_extent, scale_in
    overshoot = KeyframeMotionPlan((scale_in("word", from_scale=0.9), rise_in("line", distance_em=0.25,
                                                                               from_opacity=0.7)))
    extent = motion_extent(overshoot)
    assert extent.max_scale > 1.0  # spring_out overshoots past rest although no keyframe does
    assert extent.dy_em == (0.0, 0.25)
    caption = _caption()
    _, diagnostics = sample_keyframe_states([caption], overshoot, 60)
    env = next(iter(diagnostics["envelopes"].values()))
    assert env.max_scale_ratio <= extent.max_scale + 1e-3
    left, top, right, bottom = extent.padding(300, 80, em_px=60 * 1.2)
    assert bottom >= env.max_dy and top >= -env.min_dy and right >= 0


def test_resampling_and_replay_are_bit_identical():
    from src._3_creative.creative_plan_io import _execution_decode, _execution_encode

    captions = [_caption(),
                _caption(words=(("full", 2.4, 2.7), ("throttle", 2.7, 3.3)), primary=(1,), rows=(500, 500))]
    plan = resolve_motion_preset("soft_editorial")
    first, d1 = sample_keyframe_states(captions, plan, Fraction(30000, 1001))
    restored = KeyframeMotionPlan.from_dict(json.loads(plan.canonical_json()))
    second, d2 = sample_keyframe_states(captions, restored, Fraction(30000, 1001))
    assert first == second and d1 == d2
    # The sampled states persist through the existing approved-state execution encoding.
    encoded = json.dumps(_execution_encode(first), sort_keys=True)
    assert _execution_decode(json.loads(encoded)) == first


def test_timeline_rejects_motion_that_hides_a_spoken_word():
    fade_from_zero = KeyframeMotionPlan((fade_in("word", duration_s=0.2),))
    with pytest.raises(ValueError, match="speech onset"):
        sample_keyframe_states([_caption()], fade_from_zero, 30)
    stacked = KeyframeMotionPlan((fade_in("word", from_opacity=0.7), rise_in("line", from_opacity=0.7)))
    with pytest.raises(ValueError, match="0.49"):
        sample_keyframe_states([_caption()], stacked, 30)


def _legacy(start, end, text, x=100):
    return SubtitleState(rendered_words=[RenderedWord(text=text, x=x, y=400)], start=start, end=end)


def _owners(states, fps=Fraction(30), duration=6.0):
    timeline, owners = export_frame_owners(states, fps, duration)
    return [None if o is None else timeline[o].rendered_words[0].text for o in owners]


def test_owner_model_matches_measured_phase_threshold():
    # Measured through compose: a state starting less than half a frame after
    # frame k shows on k; from half a frame on it shows on k + 1.
    for phase, frame in ((0.0, 10), (0.25, 10), (0.475, 10), (0.525, 11), (0.9, 11)):
        owners = _owners([_legacy((10 + phase) / 30, 20 / 30, "x")])
        assert owners.index("x") == frame, phase


def test_owner_model_collapses_states_starting_inside_one_frame():
    # Measured through compose: of several states starting in one frame window
    # only the first is displayed; the state current after it shows next frame.
    f = Fraction(1, 30)
    burst = [_legacy(float((10 + Fraction(1, 10)) * f), float((10 + Fraction(11, 60)) * f), "first"),
             _legacy(float((10 + Fraction(11, 60)) * f), float((10 + Fraction(16, 60)) * f), "dropped"),
             _legacy(float((10 + Fraction(16, 60)) * f), float(30 * f), "long")]
    owners = _owners(burst)
    assert owners[9:13] == [None, "first", "long", "long"]
    assert "dropped" not in owners


@pytest.mark.parametrize("fps", FRAME_RATES)
def test_legacy_only_timeline_is_the_owner_model_on_whole_frames(fps):
    legacy = [_legacy(0.10, 0.113, "a"), _legacy(0.113, 0.126, "b"), _legacy(0.126, 0.6, "c"),
              _legacy(0.58, 0.9, "d"), _legacy(0.7, 0.75, "e"), _legacy(1.2, 1.5, "f")]
    states, diagnostics = build_frame_timeline(rate=fps, legacy_states=legacy, video_duration=2.0)
    assert [(_frame_state(states, k, fps).rendered_words[0].text if _frame_state(states, k, fps) else None)
            for k in range(round(2.0 * fps))] == _owners(legacy, fps, 2.0)
    if fps == 30:
        assert diagnostics["legacy_states_never_displayed"] >= 1  # The 13 ms steps collapse.


def test_mixed_timeline_truncates_at_the_next_segment_and_reports_it():
    animated = _caption()  # 1.00 .. 2.20 s
    legacy = [_legacy(0.2, 0.9, "before"), _legacy(2.0, 2.6, "after")]
    states, diagnostics = build_frame_timeline(
        rate=Fraction(30), legacy_states=legacy,
        animated=[(animated, resolve_motion_preset("kinetic_punch"))])
    assert [o["next"] for o in diagnostics["overlaps"]] == ["legacy[1]"]
    assert _frame_state(states, 59, 30).rendered_words[0].text == "never"
    assert _frame_state(states, 60, 30).rendered_words[0].text == "after"
    assert _frame_state(states, 26, 30).rendered_words[0].text == "before"


def test_overlapping_animated_captions_hand_off_instead_of_failing():
    first = _caption()
    second = _caption(words=(("full", 1.9, 2.3), ("throttle", 2.3, 2.8)), primary=(1,), rows=(500, 500))
    states, diagnostics = sample_keyframe_states([first, second], resolve_motion_preset("soft_editorial"), 30)
    assert diagnostics["overlaps"][0]["truncated_frames"] == export_frame_index(2.2, Fraction(30)) - 57
    assert [w.text for w in _frame_state(states, 57, 30).rendered_words] == ["full"]


def test_motion_envelope_reserves_every_sampled_offset():
    caption = _caption()
    plan = KeyframeMotionPlan((pop_in("word", amount=0.12, duration_s=0.3),
                               rise_in("line", distance_em=0.25, from_opacity=0.7, duration_s=0.3)))
    states, diagnostics = sample_keyframe_states([caption], plan, 30)
    env = next(iter(diagnostics["envelopes"].values()))
    assert env.max_scale_ratio == pytest.approx(1.12, abs=1e-3)
    assert env.max_dy > 0 and env.min_dy == 0
    assert env.reserve((100, 200, 300, 260)) == (87, 191, 313, 269 + env.max_dy)
    assert MotionEnvelope().reserve((1, 2, 3, 4)) == (1, 2, 3, 4)


def test_reanimating_approved_states_keeps_onsets_and_rest_geometry():
    approved = [
        SubtitleState(rendered_words=[RenderedWord("NEVER", 100, 400, scale=0.85, opacity=0.65)],
                      start=1.0, end=1.0133),
        SubtitleState(rendered_words=[RenderedWord("NEVER", 100, 400, scale=0.85)], start=1.0133, end=1.3),
        SubtitleState(rendered_words=[RenderedWord("NEVER", 100, 400, scale=0.85),
                                      RenderedWord("UP", 260, 400, scale=1.1)], start=1.3, end=2.0),
    ]
    caption = animated_caption_from_states(approved, font_size=72, primary_span=(1,))
    assert caption.reveal_times == (1.0, 1.3)
    assert [(w.text, w.scale, w.opacity) for w in caption.words] == [("NEVER", 0.85, 1.0), ("UP", 1.1, 1.0)]
    assert (caption.start, caption.end) == (1.0, 2.0)
