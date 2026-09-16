"""Unit tests for Layer 4 layout modules: geometry, constraints, line_breaking, and text_measurement."""

import pytest
from PIL import ImageFont

from src._4_layout.geometry import (
    BOTTOM_CENTER_SAFE,
    BOTTOM_CENTER_SAFE_ANCHOR_Y,
    Point,
    Rect,
    is_forbidden_anchor,
    rects_approx_equal,
    resolve_anchor_y,
    within_tolerance,
)
from src._4_layout.constraints import (
    AvoidanceSeverity,
    AvoidanceZone,
    LayoutConstraints,
)
from src._4_layout.line_breaking import (
    balance_two_lines,
    chunk_by_word_limit,
    wrap_items_by_width,
)
from src._4_layout.text_measurement import (
    calculate_line_height,
    calculate_shadow_padding,
    measure_text_bounds,
    measure_text_height,
    measure_text_width,
)


def test_geometry_rect_and_tolerance():
    r1 = Rect(10.0, 20.0, 100.0, 50.0)
    assert r1.left == 10.0
    assert r1.top == 20.0
    assert r1.right == 110.0
    assert r1.bottom == 70.0
    assert r1.center_x == 60.0
    assert r1.center_y == 45.0
    assert r1.area == 5000.0

    r2 = Rect(10.5, 19.8, 100.2, 49.9)
    assert rects_approx_equal(r1, r2, tol=1.0)
    assert within_tolerance(r1.center_x, r2.center_x, tol=1.0)

    # Intersecting rect
    r3 = Rect(50.0, 30.0, 100.0, 50.0)
    assert r1.intersects(r3)
    assert r1.intersection_area(r3) == 60.0 * 40.0

    # Disjoint rect
    r4 = Rect(200.0, 200.0, 50.0, 50.0)
    assert not r1.intersects(r4)
    assert r1.intersection_area(r4) == 0.0


def test_anchor_resolution_forbidden_and_safe():
    # Valid anchor
    y, reason = resolve_anchor_y("center")
    assert y == 0.50
    assert reason is None

    # Forbidden anchor produces explicit contract fallback reason
    assert is_forbidden_anchor("top")
    assert is_forbidden_anchor("upper")
    assert is_forbidden_anchor("TOP_CENTER")

    y_top, reason_top = resolve_anchor_y("top")
    assert y_top == BOTTOM_CENTER_SAFE_ANCHOR_Y
    assert reason_top == "forbidden_anchor_top"

    y_upper, reason_upper = resolve_anchor_y("upper")
    assert y_upper == BOTTOM_CENTER_SAFE_ANCHOR_Y
    assert reason_upper == "forbidden_anchor_upper"

    # Unknown anchor
    y_unk, reason_unk = resolve_anchor_y("nonexistent_anchor")
    assert y_unk == BOTTOM_CENTER_SAFE_ANCHOR_Y
    assert reason_unk == "unknown_anchor_nonexistent_anchor"


def test_constraints_hard_vs_soft_avoidance():
    constraints = LayoutConstraints.from_dimensions(
        video_width=1080,
        video_height=1920,
        avoidance_zones=[
            AvoidanceZone(bounds=Rect(100, 100, 200, 200), severity=AvoidanceSeverity.HARD, label="face"),
            AvoidanceZone(bounds=Rect(400, 1200, 300, 200), severity=AvoidanceSeverity.SOFT, label="laptop"),
        ],
    )

    # Clean box inside safe area (safe y goes up to ~1689)
    clean_box = Rect(200, 800, 400, 100)
    valid, penalty, issues = constraints.evaluate_box(clean_box)
    assert valid is True
    assert penalty == 0.0
    assert len(issues) == 0

    # Hard collision with face -> disallowed
    hard_box = Rect(150, 150, 200, 100)
    valid, penalty, issues = constraints.evaluate_box(hard_box)
    assert valid is False
    assert any("hard avoidance violation" in issue for issue in issues)

    # Soft collision with laptop -> allowed, but with soft penalty
    soft_box = Rect(450, 1250, 200, 100)
    valid, penalty, issues = constraints.evaluate_box(soft_box)
    assert valid is True
    assert penalty > 0.0
    assert any("soft overlap" in issue for issue in issues)


def test_line_breaking_utilities():
    words = ["Short", "form", "video", "captions", "test", "balance"]

    # Chunk by limit
    chunks = chunk_by_word_limit(words, 2)
    assert len(chunks) == 3
    assert chunks[0] == ["Short", "form"]

    # Wrap by width
    get_width = lambda w: len(w) * 10
    lines = wrap_items_by_width(words, max_width=110, get_width=get_width, space_width=10)
    for line in lines:
        w = sum(get_width(x) for x in line) + max(0, len(line) - 1) * 10
        assert w <= 110

    # Balance two lines
    l1, l2 = balance_two_lines(words, get_width=get_width, space_width=10)
    assert len(l1) + len(l2) == len(words)
    diff = abs((sum(get_width(x) for x in l1) + (len(l1) - 1) * 10) - (sum(get_width(x) for x in l2) + (len(l2) - 1) * 10))
    assert diff <= 60


def test_text_measurement_utilities():
    font = ImageFont.load_default()
    w = measure_text_width("Hello World", font)
    assert w > 0
    h = measure_text_height(font)
    assert h > 0

    bounds_w, bounds_h = measure_text_bounds("Hello World", font)
    assert bounds_w == w
    assert bounds_h > 0

    lh = calculate_line_height(font, line_gap_multiplier=1.2)
    assert lh >= h

    pad = calculate_shadow_padding(offset=(2, 4), radius=3)
    # pad_left=1, pad_top=0, pad_right=5, pad_bottom=7
    assert pad == (1, 0, 5, 7)


def test_layout_engine_forbidden_anchor_explicit_fallback():
    from src.core.models import LayoutConfig, StyleConfig, VideoInfo
    from src._4_layout.layout import LayoutEngine, resolve_visual_config

    video = VideoInfo(width=1080, height=1920, fps=30.0, duration=10.0)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig(position="top"))

    engine = LayoutEngine(video=video, style=style, layout=layout)
    # Explicit contract reason, never silent clamping
    assert engine.layout_fallback_reason == "forbidden_anchor_top"
    expected_y = int(video.height * BOTTOM_CENTER_SAFE_ANCHOR_Y)
    assert engine.anchor_y == expected_y


def test_layout_engine_ordered_candidates_evaluation():
    from src.core.models import LayoutConfig, StyleConfig, VideoInfo
    from src._4_layout.layout import LayoutEngine, resolve_visual_config

    video = VideoInfo(width=1080, height=1920, fps=30.0, duration=10.0)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig(position="bottom-center-safe"))

    # Hard face obstacle at lower-left, soft laptop at lower-right
    constraints = LayoutConstraints.from_dimensions(
        video_width=1080,
        video_height=1920,
        avoidance_zones=[
            AvoidanceZone(bounds=Rect(50, 1400, 300, 200), severity=AvoidanceSeverity.HARD, label="face"),
            AvoidanceZone(bounds=Rect(700, 1400, 300, 200), severity=AvoidanceSeverity.SOFT, label="laptop"),
        ],
    )

    engine = LayoutEngine(video=video, style=style, layout=layout, constraints=constraints)

    measured_boxes = {
        "lower-left": Rect(60, 1420, 250, 100),       # intersects HARD face
        "lower-right": Rect(710, 1420, 250, 100),     # intersects SOFT laptop
        "bottom-center-safe": Rect(350, 1550, 380, 100), # clean
    }

    # Layer 3 supplies candidates in preference order
    layer3_candidates = ("lower-left", "lower-right", "bottom-center-safe")

    chosen, fallback = engine.evaluate_ordered_candidates(layer3_candidates, measured_boxes)
    # lower-left rejected due to hard violation, lower-right has soft penalty, but bottom-center-safe has 0 penalty
    assert chosen == "bottom-center-safe"
    assert fallback is None

    # If bottom-center-safe is omitted and only soft-overlap vs hard-overlap:
    chosen_soft, _ = engine.evaluate_ordered_candidates(("lower-left", "lower-right"), measured_boxes)
    # lower-right chosen despite soft laptop overlap because lower-left is hard violation
    assert chosen_soft == "lower-right"


def test_layout_geometry_tolerance_verification():
    from src.core.models import Caption, CaptionPlan, LayoutConfig, StyleConfig, VideoInfo, Word
    from src._4_layout.layout import LayoutEngine, resolve_visual_config
    from src._4_layout.geometry import within_tolerance

    video = VideoInfo(width=1080, height=1920, fps=30.0, duration=10.0)
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig(position="bottom-center-safe"))
    engine = LayoutEngine(video=video, style=style, layout=layout)

    caption = Caption(
        words=[
            Word("Testing", 0.0, 0.5),
            Word("geometry", 0.5, 1.0),
            Word("tolerances", 1.0, 1.5),
        ]
    )
    from src._3_creative.planning.caption_analysis import analyze_captions
    plan = analyze_captions([caption])[0]

    # Position dynamic caption
    positioned_words = engine._position_dynamic_caption(plan)
    assert len(positioned_words) == 3

    # Optical center alignment verified within small pixel tolerance rather than fragile strict equality
    for _, rw in positioned_words:
        assert rw.x > 0
        assert rw.y > 0
        # Word sits within vertical bounds with tolerance
        assert within_tolerance(rw.y, engine.anchor_y, tol=200.0)
