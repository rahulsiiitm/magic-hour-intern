import unittest
from dataclasses import replace
import numpy as np

from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    FrameAnalysis,
    LayoutConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._3_creative.placement.podcast_placement import (
    BOTTOM_CENTER_SAFE,
    CENTER_MIDDLE,
    LEFT_MIDDLE,
    RIGHT_MIDDLE,
    PodcastPlacementPlanner,
    PodcastStabilityConfig,
)


def _make_plan(text: str, start: float, end: float) -> CaptionPlan:
    words = []
    tokens = text.split()
    step = (end - start) / max(1, len(tokens))
    for i, token in enumerate(tokens):
        words.append(Word(token, start + i * step, start + (i + 1) * step))
    return CaptionPlan(
        caption=Caption(words=words),
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=CaptionStyle(font_color="#ffffff", active_color="#ffff00", keyword_color="#ff0000"),
    )


def _make_frame_analysis(
    timestamp: float,
    frame_index: int,
    person_boxes: list[tuple[float, float, float, float]],
    shape: tuple[int, int] = (90, 160),
    scene_cut: bool = False,
) -> FrameAnalysis:
    """Create a FrameAnalysis with rectangular person segments.

    Each box is (cx, cy, w, h) in normalized coordinates 0.0..1.0.
    """
    h, w = shape
    pmap = np.zeros((h, w), dtype=np.uint8)
    for cx, cy, bw, bh in person_boxes:
        x0 = int(round((cx - bw / 2) * w))
        x1 = int(round((cx + bw / 2) * w))
        y0 = int(round((cy - bh / 2) * h))
        y1 = int(round((cy + bh / 2) * h))
        x0 = max(0, min(w, x0))
        x1 = max(0, min(w, x1))
        y0 = max(0, min(h, y0))
        y1 = max(0, min(h, y1))
        pmap[y0:y1, x0:x1] = 255

    return FrameAnalysis(
        timestamp=timestamp,
        frame_index=frame_index,
        map_width=w,
        map_height=h,
        person_map=pmap,
        clutter_map=np.zeros((h, w), dtype=np.uint8),
        motion_map=np.zeros((h, w), dtype=np.uint8),
        foreground_type="person" if person_boxes else "none",
        person_confidence=0.9 if person_boxes else 0.0,
        scene_cut=scene_cut,
    )


class TestPodcastPlacement(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(
            width=1280,
            height=720,
            fps=30.0,
            duration=30.0,
        )
        self.layout = LayoutConfig(
            position="bottom-center-safe",
            margin_x=60,
            margin_y=40,
        )

    def test_placement_remains_stable_within_same_shot(self):
        """Placement remains fixed across captions in the same continuous camera shot."""
        planner = PodcastPlacementPlanner(self.video, self.layout, category="podcast-interview")
        plan1 = _make_plan("First phrase in shot", 1.0, 3.0)
        plan2 = _make_plan("Second phrase in shot", 3.0, 5.0)
        plan3 = _make_plan("Third phrase in shot", 5.0, 7.0)

        # Single continuous shot with speaker on right
        frames = [
            _make_frame_analysis(1.5, 0, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(2.0, 1, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(2.5, 2, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(3.5, 3, [(0.74, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(4.0, 4, [(0.76, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(4.5, 5, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(5.5, 6, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(6.0, 7, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(6.5, 8, [(0.75, 0.5, 0.35, 0.7)]),
        ]
        placements, decisions = planner.plan_placements([plan1, plan2, plan3], frames)
        self.assertEqual(len(decisions), 3)
        self.assertEqual([d.final_placement for d in decisions], [LEFT_MIDDLE, LEFT_MIDDLE, LEFT_MIDDLE])
        self.assertEqual(decisions[0].shot_id, decisions[1].shot_id)
        self.assertEqual(decisions[1].shot_id, decisions[2].shot_id)

    def test_temporary_gesture_does_not_trigger_switch(self):
        """Temporary hand gesture in center does not break shot-locked CENTER_MIDDLE placement."""
        planner = PodcastPlacementPlanner(self.video, self.layout, category="podcast-interview")
        plan1 = _make_plan("Initial clear two shot", 1.0, 3.0)
        plan2 = _make_plan("Guest gestures with hand into center", 3.0, 5.0)
        plan3 = _make_plan("Center is open again", 5.0, 7.0)

        # Plan 1: clear two-shot -> CENTER_MIDDLE
        frames1 = [_make_frame_analysis(t, i, [(0.18, 0.5, 0.20, 0.7), (0.82, 0.5, 0.20, 0.7)]) for i, t in enumerate([1.5, 2.0, 2.5])]
        # Plan 2: hand enters center temporarily in one frame
        frames2 = [
            _make_frame_analysis(3.5, 3, [(0.18, 0.5, 0.20, 0.7), (0.82, 0.5, 0.20, 0.7)]),
            _make_frame_analysis(4.0, 4, [(0.18, 0.5, 0.20, 0.7), (0.82, 0.5, 0.20, 0.7), (0.50, 0.5, 0.12, 0.2)]),  # hand
            _make_frame_analysis(4.5, 5, [(0.18, 0.5, 0.20, 0.7), (0.82, 0.5, 0.20, 0.7)]),
        ]
        # Plan 3: clear two-shot
        frames3 = [_make_frame_analysis(t, i + 6, [(0.18, 0.5, 0.20, 0.7), (0.82, 0.5, 0.20, 0.7)]) for i, t in enumerate([5.5, 6.0, 6.5])]

        all_frames = frames1 + frames2 + frames3
        placements, decisions = planner.plan_placements([plan1, plan2, plan3], all_frames)

        # All 3 remain in CENTER_MIDDLE; transient gesture was suppressed
        self.assertEqual([d.final_placement for d in decisions], [CENTER_MIDDLE, CENTER_MIDDLE, CENTER_MIDDLE])
        self.assertEqual(decisions[1].fallback_reason, "temporary_gesture_suppressed")

    def test_sustained_unsafe_occupancy_triggers_fallback(self):
        """Sustained center blockage across consecutive captions triggers safe fallback."""
        planner = PodcastPlacementPlanner(self.video, self.layout, category="podcast-interview")
        plan1 = _make_plan("Initial clear two shot", 1.0, 3.0)
        plan2 = _make_plan("Subject moves into center permanently", 3.0, 5.0)
        plan3 = _make_plan("Subject still in center", 5.0, 7.0)

        # Plan 1: clear center
        frames1 = [_make_frame_analysis(t, i, [(0.18, 0.5, 0.20, 0.7), (0.82, 0.5, 0.20, 0.7)]) for i, t in enumerate([1.5, 2.0, 2.5])]
        # Plan 2: sustained heavy occupancy in center across all frames
        frames2 = [_make_frame_analysis(t, i + 3, [(0.50, 0.5, 0.50, 0.8)]) for i, t in enumerate([3.5, 4.0, 4.5])]
        # Plan 3: second consecutive caption with sustained heavy occupancy
        frames3 = [_make_frame_analysis(t, i + 6, [(0.50, 0.5, 0.50, 0.8)]) for i, t in enumerate([5.5, 6.0, 6.5])]

        all_frames = frames1 + frames2 + frames3
        placements, decisions = planner.plan_placements([plan1, plan2, plan3], all_frames)

        self.assertEqual(decisions[0].final_placement, CENTER_MIDDLE)
        # Plan 2 is first unsafe caption -> temporary suppression
        self.assertEqual(decisions[1].final_placement, CENTER_MIDDLE)
        # Plan 3 is second consecutive unsafe caption -> sustained unsafe override!
        self.assertEqual(decisions[2].final_placement, BOTTOM_CENTER_SAFE)
        self.assertEqual(decisions[2].fallback_reason, "sustained_unsafe_override")

    def test_actual_shot_change_recomputes_placement(self):
        """Actual camera cuts recompute placement immediately."""
        planner = PodcastPlacementPlanner(self.video, self.layout, category="podcast-interview")
        plan1 = _make_plan("Single speaker on left", 1.0, 3.0)
        plan2 = _make_plan("Cut to two-person shot", 3.0, 5.0)
        plan3 = _make_plan("Cut to speaker on right", 5.0, 7.0)

        # Shot 1: person left -> RIGHT_MIDDLE
        frames1 = [_make_frame_analysis(t, i, [(0.25, 0.5, 0.35, 0.7)]) for i, t in enumerate([1.5, 2.0, 2.5])]
        # Camera cut at 3.0s!
        frames2 = [
            _make_frame_analysis(3.0, 3, [(0.18, 0.5, 0.20, 0.7), (0.82, 0.5, 0.20, 0.7)], scene_cut=True),
            _make_frame_analysis(3.5, 4, [(0.18, 0.5, 0.20, 0.7), (0.82, 0.5, 0.20, 0.7)]),
            _make_frame_analysis(4.0, 5, [(0.18, 0.5, 0.20, 0.7), (0.82, 0.5, 0.20, 0.7)]),
        ]
        # Camera cut at 5.0s!
        frames3 = [
            _make_frame_analysis(5.0, 6, [(0.75, 0.5, 0.35, 0.7)], scene_cut=True),
            _make_frame_analysis(5.5, 7, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(6.0, 8, [(0.75, 0.5, 0.35, 0.7)]),
        ]

        all_frames = frames1 + frames2 + frames3
        placements, decisions = planner.plan_placements([plan1, plan2, plan3], all_frames)

        self.assertEqual([d.final_placement for d in decisions], [
            RIGHT_MIDDLE,
            CENTER_MIDDLE,
            LEFT_MIDDLE,
        ])
        self.assertNotEqual(decisions[0].shot_id, decisions[1].shot_id)
        self.assertNotEqual(decisions[1].shot_id, decisions[2].shot_id)

    def test_non_podcast_behavior_unchanged(self):
        """Videos outside podcast/interview category always use default BOTTOM_CENTER_SAFE."""
        planner = PodcastPlacementPlanner(self.video, self.layout, category="cinematic-story")
        plan = _make_plan("Narrative non-podcast clip", 1.0, 3.0)
        frames = [_make_frame_analysis(t, i, [(0.75, 0.5, 0.35, 0.7)]) for i, t in enumerate([1.5, 2.0, 2.5])]
        placements, decisions = planner.plan_placements([plan], frames)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].final_placement, BOTTOM_CENTER_SAFE)
        self.assertEqual(decisions[0].fallback_reason, "non_podcast_category")

    def test_deterministic_result(self):
        """Identical inputs produce identical results on repeated calls."""
        planner = PodcastPlacementPlanner(self.video, self.layout, category="podcast-interview")
        plans = [_make_plan("Phrase A", 1.0, 3.0), _make_plan("Phrase B", 3.0, 5.0)]
        frames = [
            _make_frame_analysis(1.5, 0, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(2.0, 1, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(2.5, 2, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(3.5, 3, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(4.0, 4, [(0.75, 0.5, 0.35, 0.7)]),
            _make_frame_analysis(4.5, 5, [(0.75, 0.5, 0.35, 0.7)]),
        ]
        p1, d1 = planner.plan_placements(plans, frames)
        p2, d2 = planner.plan_placements(plans, frames)

        self.assertEqual(
            [(p.placement.name, p.placement.x, p.placement.y) for p in p1],
            [(p.placement.name, p.placement.x, p.placement.y) for p in p2],
        )
        self.assertEqual(
            [(d.final_placement, d.shot_id, d.fallback_reason) for d in d1],
            [(d.final_placement, d.shot_id, d.fallback_reason) for d in d2],
        )

    def test_single_speaker_left_selects_right_middle(self):
        planner = PodcastPlacementPlanner(self.video, self.layout, category="podcast-interview")
        plan = _make_plan("Speaker on the left", 1.0, 3.0)
        frames = [_make_frame_analysis(t, i, [(0.25, 0.5, 0.35, 0.7)]) for i, t in enumerate([1.5, 2.0, 2.5])]
        placements, decisions = planner.plan_placements([plan], frames)
        self.assertEqual(decisions[0].final_placement, RIGHT_MIDDLE)

    def test_long_form_speaker_adjacent_mode_moves_side_caption_closer(self):
        """Long-form tuning shifts only the side geometry, not the anchor choice."""
        plan = _make_plan("Speaker on the left", 1.0, 3.0)
        frames = [
            _make_frame_analysis(t, i, [(0.25, 0.5, 0.35, 0.70)])
            for i, t in enumerate((1.5, 2.0, 2.5))
        ]
        stability = PodcastStabilityConfig(enable_v1_1=True)
        baseline, baseline_decisions = PodcastPlacementPlanner(
            self.video, self.layout, category="podcast-interview", stability=stability,
        ).plan_placements([plan], frames)
        adjacent, adjacent_decisions = PodcastPlacementPlanner(
            self.video,
            self.layout,
            category="podcast-interview",
            stability=stability,
            speaker_adjacent=True,
        ).plan_placements([plan], frames)

        self.assertEqual(baseline_decisions[0].final_placement, RIGHT_MIDDLE)
        self.assertEqual(adjacent_decisions[0].final_placement, RIGHT_MIDDLE)
        self.assertLess(adjacent[0].placement.x, baseline[0].placement.x)

    def test_long_form_centered_speaker_uses_clear_adjacent_space(self):
        plan = _make_plan("Centered speaker with room", 1.0, 3.0)
        frames = [
            _make_frame_analysis(t, i, [(0.50, 0.5, 0.30, 0.70)])
            for i, t in enumerate((1.5, 2.0, 2.5))
        ]
        planner = PodcastPlacementPlanner(
            self.video, self.layout, category="podcast-interview",
            stability=PodcastStabilityConfig(enable_v1_1=True),
            speaker_adjacent=True,
        )
        placements, decisions = planner.plan_placements([plan], frames)
        self.assertIn(decisions[0].final_placement, (LEFT_MIDDLE, RIGHT_MIDDLE))
        self.assertFalse(decisions[0].candidate_metrics[decisions[0].final_placement]["unsafe"])
        self.assertLess(placements[0].placement.y, self.video.height * 0.70)

    def test_long_form_stable_moderate_detection_uses_clear_side(self):
        plan = _make_plan("A speaker beside free space", 1.0, 3.0)
        frames = [
            replace(
                _make_frame_analysis(t, i, [(0.62, 0.5, 0.30, 0.70)]),
                person_confidence=0.60,
            )
            for i, t in enumerate((1.5, 2.0, 2.5))
        ]
        planner = PodcastPlacementPlanner(
            self.video, self.layout, category="podcast-interview",
            stability=PodcastStabilityConfig(enable_v1_1=True),
            speaker_adjacent=True,
        )
        _, decisions = planner.plan_placements([plan], frames)
        self.assertEqual(decisions[0].final_placement, LEFT_MIDDLE)

    def test_long_form_face_evidence_sets_speaker_adjacent_height(self):
        frames = [
            replace(
                _make_frame_analysis(t, i, [(0.60, 0.5, 0.30, 0.70)]),
                face_boxes=((0.52, 0.18, 0.67, 0.42),),
            )
            for i, t in enumerate((1.5, 2.0, 2.5))
        ]
        planner = PodcastPlacementPlanner(
            self.video, self.layout, category="podcast-interview",
            stability=PodcastStabilityConfig(enable_v1_1=True),
            speaker_adjacent=True,
        )
        near_face = planner._speaker_adjacent_coordinate(LEFT_MIDDLE, (280, 70), frames)
        without_faces = [replace(frame, face_boxes=()) for frame in frames]
        body_proxy = planner._speaker_adjacent_coordinate(LEFT_MIDDLE, (280, 70), without_faces)
        self.assertLess(near_face.y, body_proxy.y)
        self.assertAlmostEqual(
            near_face.y + near_face.height / 2,
            (0.18 + (0.42 - 0.18) * 0.73) * self.video.height,
            delta=2,
        )

    def test_long_form_face_box_rejects_held_side_anchor(self):
        plans = [
            _make_plan("Speaker on left", 1.0, 3.0),
            _make_plan("Face enters caption region", 3.0, 5.0),
        ]
        first = [
            _make_frame_analysis(t, i, [(0.25, 0.5, 0.30, 0.70)])
            for i, t in enumerate((1.5, 2.0, 2.5))
        ]
        second = [
            replace(
                _make_frame_analysis(t, i + 3, [(0.25, 0.5, 0.30, 0.70)]),
                face_boxes=((0.68, 0.34, 0.82, 0.54),),
            )
            for i, t in enumerate((3.5, 4.0, 4.5))
        ]
        planner = PodcastPlacementPlanner(
            self.video, self.layout, category="podcast-interview",
            stability=PodcastStabilityConfig(enable_v1_1=True),
            speaker_adjacent=True,
        )
        _, decisions = planner.plan_placements(plans, first + second)
        self.assertEqual(decisions[0].final_placement, RIGHT_MIDDLE)
        self.assertTrue(decisions[1].candidate_metrics[RIGHT_MIDDLE]["unsafe"])
        self.assertNotEqual(decisions[1].final_placement, RIGHT_MIDDLE)

    def test_long_form_acquires_clear_side_after_bottom_fallback(self):
        plans = [
            _make_plan("No speaker yet", 1.0, 2.0),
            _make_plan("Speaker appears", 2.0, 3.0),
        ]
        frames = [
            _make_frame_analysis(t, i, [(0.50, 0.5, 0.30, 0.70)])
            for i, t in enumerate((2.2, 2.5, 2.8))
        ]
        planner = PodcastPlacementPlanner(
            self.video, self.layout, category="podcast-interview",
            stability=PodcastStabilityConfig(enable_v1_1=True),
            speaker_adjacent=True,
        )
        _, decisions = planner.plan_placements(plans, frames)
        self.assertEqual(decisions[0].final_placement, BOTTOM_CENTER_SAFE)
        self.assertIn(decisions[1].final_placement, (LEFT_MIDDLE, RIGHT_MIDDLE))
        self.assertEqual(decisions[1].selection_reason, "speaker_anchor_acquired")

    def test_talking_head_is_routed_by_the_dedicated_planner(self):
        self.assertTrue(PodcastPlacementPlanner(
            self.video, self.layout, category="talking-head",
        ).is_podcast)

    def test_two_people_center_occupied_selects_bottom_center(self):
        planner = PodcastPlacementPlanner(self.video, self.layout, category="podcast-interview")
        plan = _make_plan("Two people crowded in center", 1.0, 3.0)
        frames = [_make_frame_analysis(t, i, [(0.32, 0.5, 0.24, 0.7), (0.68, 0.5, 0.24, 0.7)]) for i, t in enumerate([1.5, 2.0, 2.5])]
        placements, decisions = planner.plan_placements([plan], frames)
        self.assertEqual(decisions[0].final_placement, BOTTOM_CENTER_SAFE)
        self.assertEqual(decisions[0].fallback_reason, "center_occupied")

    def test_centered_subject_selects_bottom_center(self):
        planner = PodcastPlacementPlanner(self.video, self.layout, category="podcast-interview")
        plan = _make_plan("Centered subject", 1.0, 3.0)
        frames = [_make_frame_analysis(t, i, [(0.50, 0.5, 0.40, 0.75)]) for i, t in enumerate([1.5, 2.0, 2.5])]
        placements, decisions = planner.plan_placements([plan], frames)
        self.assertEqual(decisions[0].final_placement, BOTTOM_CENTER_SAFE)
        self.assertEqual(decisions[0].fallback_reason, "person_centered")

    def test_uncertain_detection_selects_bottom_center(self):
        planner = PodcastPlacementPlanner(self.video, self.layout, category="podcast-interview")
        plan = _make_plan("Uncertain frames", 1.0, 3.0)
        frames = [
            _make_frame_analysis(1.5, 0, []),
            _make_frame_analysis(2.0, 1, [(0.25, 0.5, 0.3, 0.6)]),
            _make_frame_analysis(2.5, 2, [(0.2, 0.5, 0.2, 0.6), (0.8, 0.5, 0.2, 0.6)]),
        ]
        placements, decisions = planner.plan_placements([plan], frames)
        self.assertEqual(decisions[0].final_placement, BOTTOM_CENTER_SAFE)
        self.assertEqual(decisions[0].fallback_reason, "uncertain_detection")


if __name__ == "__main__":
    unittest.main()
