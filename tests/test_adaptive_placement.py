"""Regression checks for visible holds, camera cuts and real video timestamps."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import av
import numpy as np

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._0_media.ffmpeg import run_ffmpeg, get_video_info
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import (Caption, FrameAnalysis, LayoutConfig, Placement,
                                        PlacementPlan, StyleConfig, VideoInfo, VisionConfig, Word)
from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner, generate_adaptive_candidates
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def frame(time, person=None, cut=False):
    empty = np.zeros((100, 160), dtype=np.uint8)
    return FrameAnalysis(time, round(time * 1000), 160, 100,
                         empty if person is None else person, empty, empty, scene_cut=cut)


class AdaptivePlacementTests(unittest.TestCase):
    def test_hold_checks_late_intrusion_and_does_not_include_next_shot(self):
        v = VideoInfo(1600, 1000, 30, 4)
        planner = PlacementPlanner(v, LayoutConfig(margin_x=80, margin_y=50), adaptive=True)
        occupied = np.zeros((100, 160), dtype=np.uint8)
        occupied[30:50, 90:130] = 255
        samples = [frame(0), frame(.2), frame(.4), frame(2, occupied), frame(3, cut=True)]
        picked = planner._sample_visible_frames(0, 3, samples, [f.timestamp for f in samples])
        self.assertIn(samples[3], picked)
        self.assertNotIn(samples[4], picked)
        metrics = planner._candidate_metrics(Placement('test', 900, 300, 400, 200), picked, None)
        self.assertEqual(metrics['person'], 1.)

    def test_planner_splits_held_caption_at_cut(self):
        plans = analyze_captions([Caption([Word('First', .1, .4)]), Caption([Word('Next', 3, 3.4)])])
        planner = PlacementPlanner(VideoInfo(1600, 1000, 30, 4), LayoutConfig(margin_x=80, margin_y=50),
                                   adaptive=True, reveal_offset=.03)
        result = planner.plan(plans, [frame(0), frame(1), frame(2, cut=True), frame(3), frame(3.8)],
                              [(200, 100), (200, 100)])
        self.assertEqual([(p.display_start, p.display_end) for p in result], [(.13, 2), (2, 3.03), (3.03, 4)])
        self.assertIs(result[0].caption_plan, result[1].caption_plan)
        self.assertEqual(result[1].change_reason, 'scene-cut')

    def test_cut_moves_held_text_without_restarting_or_disclosing_next_word(self):
        v = VideoInfo(1280, 720, 30, 4)
        s, l = resolve_visual_config(v, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
        engine = LayoutEngine(v, s, l)
        plans = analyze_captions([Caption([Word('First', .1, .4)]), Caption([Word('Next', 3, 3.4)])])
        placements = [
            PlacementPlan(plans[0], Placement('left', 100, 150, *engine.measure_dynamic_caption(plans[0])),
                          display_start=.13, display_end=2),
            PlacementPlan(plans[0], Placement('right', 700, 200, *engine.measure_dynamic_caption(plans[0])),
                          display_start=2, display_end=3.03),
            PlacementPlan(plans[1], Placement('right', 700, 200, *engine.measure_dynamic_caption(plans[1])),
                          display_start=3.03, display_end=4),
        ]
        states = engine.build_dynamic_states(plans, placements)
        before = next(s for s in states if s.start < 2 and s.end == 2)
        after = next(s for s in states if s.start == 2)
        self.assertEqual([w.text for w in after.rendered_words], ['First'])
        self.assertEqual(after.rendered_words[0].opacity, 1)
        self.assertFalse(after.is_caption_entrance)
        self.assertEqual(after.rendered_words[0].x - before.rendered_words[0].x, 600)
        self.assertEqual(after.rendered_words[0].y - before.rendered_words[0].y, 50)
        self.assertTrue(all(a.end == b.start for a, b in zip(states, states[1:])))

    def test_interior_candidates_and_clearance_keep_text_off_people(self):
        v = VideoInfo(1600, 1000, 30, 4)
        l = LayoutConfig(margin_x=80, margin_y=50)
        candidates = generate_adaptive_candidates(v, (350, 130), l)
        self.assertIn('upper-center', [p.name for p in candidates])
        for p in candidates:
            self.assertGreaterEqual(p.x, l.margin_x)
            self.assertLessEqual(p.x + p.width, v.width - l.margin_x)
            self.assertGreaterEqual(p.y, l.margin_y)
            self.assertLessEqual(p.y + p.height, v.height - l.margin_y)
        person = np.zeros((100, 160), dtype=np.uint8)
        person[20:, :65] = 255
        plans = analyze_captions([Caption([Word('Caption', .1, 1)])])
        selected = PlacementPlanner(v, l, adaptive=True).plan(plans, [frame(0, person)], [(350, 130)])[0]
        self.assertEqual(selected.person_overlaps[selected.placement.name], 0)
        self.assertGreater(selected.placement.x, 650)

    def test_vfr_vision_uses_decoded_pts_and_detects_cut_between_samples(self):
        # A sparse VFR fixture makes index / average FPS observably wrong.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'vfr.mp4'
            run_ffmpeg('-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=red:s=160x100:r=30:d=1',
                       '-f', 'lavfi', '-i', 'color=blue:s=160x100:r=30:d=1',
                       '-filter_complex', "[0:v][1:v]concat=n=2:v=1:a=0,select='lt(t,0.3)+gt(t,0.8)'[v]",
                       '-map', '[v]', '-fps_mode', 'vfr', '-c:v', 'libx264', str(source))
            with av.open(str(source)) as container:
                pts = [float(f.pts * f.time_base) for f in container.decode(video=0)]
            result = SimpleNamespace(masks=None, boxes=None)
            with patch('ultralytics.YOLO') as model:
                model.return_value.predict.return_value = [result]
                frames = VisionAnalyzer(VisionConfig(analysis_fps=2, device='cpu', long_side=160)).analyze(
                    source, get_video_info(source))
            for f in frames:
                self.assertAlmostEqual(f.timestamp, pts[f.frame_index], places=4)
            self.assertTrue(any(f.scene_cut and abs(f.timestamp - 1) < .001 for f in frames))


if __name__ == '__main__':
    unittest.main()
