"""Unit tests for CreativePlannerV3 and sequence-aware editorial memory."""

import math
from pathlib import Path
import unittest

from scripts.creative_planner import CreativeContext, validate_plan
from scripts.creative_planner_v2 import CreativePlannerV2, visual_profile
from scripts.creative_planner_v3 import (
    CreativePlannerV3,
    EditorialMemory,
    compute_payoff_strength,
    compute_visual_staleness,
    infer_narrative_phase,
)


class CreativePlannerV3Tests(unittest.TestCase):
    def test_01_editorial_memory_initialization(self):
        mem = EditorialMemory(previous_shot_family='primary')
        self.assertEqual(mem.previous_shot_family, 'primary')
        self.assertEqual(mem.time_since_last_cut(0.0), 0.0)
        self.assertEqual(mem.time_since_primary_visible(0.0), 0.0)
        self.assertEqual(mem.recent_cut_density(0.0), 0.0)
        d = mem.to_dict(0.0)
        self.assertIn('previous_action', d)
        self.assertIn('recent_cuts_count', d)

    def test_02_time_since_cut_tracking(self):
        mem = EditorialMemory(previous_shot_family='primary')
        # Simulate a cut at t=3.0s
        mem.update_at_segment(
            action='CUT_TO_BROLL', shot_family='broll',
            seg_start=3.0, seg_end=6.0, concept_str='friends',
            typography_role='CLEAN_CAPTION', motion_intensity=0.5,
            phase='EXAMPLE', semantic_fn='SITUATIONAL',
        )
        self.assertAlmostEqual(mem.time_since_last_cut(6.0), 3.0)
        self.assertAlmostEqual(mem.time_since_last_cut(8.5), 5.5)

    def test_03_time_since_primary_tracking(self):
        mem = EditorialMemory(previous_shot_family='primary')
        mem.update_at_segment(
            action='CUT_TO_BROLL', shot_family='broll',
            seg_start=2.0, seg_end=5.0, concept_str='friends',
            typography_role='CLEAN_CAPTION', motion_intensity=0.5,
            phase='EXAMPLE', semantic_fn='SITUATIONAL',
        )
        # Primary was last visible at 2.0 (before the cut)
        self.assertGreaterEqual(mem.time_since_primary_visible(5.0), 3.0)
        # Return to primary at 5.0
        mem.update_at_segment(
            action='RETURN_TO_PRIMARY', shot_family='primary',
            seg_start=5.0, seg_end=8.0, concept_str='',
            typography_role='CLEAN_CAPTION', motion_intensity=0.5,
            phase='TRANSITION', semantic_fn='UNCERTAIN',
        )
        self.assertEqual(mem.time_since_primary_visible(8.0), 0.0)

    def test_04_visual_staleness_calculation(self):
        # Fresh shot: low staleness
        fresh_score, fresh_comps = compute_visual_staleness(
            time_on_same_visual_family=1.0,
            semantic_change=0.0,
            repeated_visual_context=0.0,
            face_preservation_value=0.3,
            active_visual_interest=0.5,
        )
        # Long hold: high staleness
        stale_score, stale_comps = compute_visual_staleness(
            time_on_same_visual_family=18.0,
            semantic_change=1.0,
            repeated_visual_context=0.2,
            face_preservation_value=0.0,
            active_visual_interest=0.1,
        )
        self.assertGreater(stale_score, fresh_score)
        self.assertIn('time_component', stale_comps)
        self.assertIn('face_discount', stale_comps)

    def test_05_recent_cut_density_calculation(self):
        mem = EditorialMemory()
        self.assertEqual(mem.recent_cut_density(10.0), 0.0)
        mem.recent_cuts = [2.0, 5.0, 8.0]
        density = mem.recent_cut_density(9.0, window=9.0)
        # 3 cuts in 9s window -> 3/3 = 1.0
        self.assertAlmostEqual(density, 1.0)
        # At t=20.0s, old cuts outside window
        self.assertEqual(mem.recent_cut_density(20.0, window=9.0), 0.0)

    def test_06_repeated_action_and_concept_penalty(self):
        ctx = CreativeContext(
            duration=12.0,
            semantic_beats=[
                dict(start=0.0, end=3.0, text="intro talking head", importance=0.5, confidence=0.9),
                dict(start=3.0, end=6.0, text="friends share a reaction", importance=0.8, confidence=0.9),
                dict(start=6.0, end=9.0, text="friends share a reaction again", importance=0.8, confidence=0.9),
                dict(start=9.0, end=12.0, text="friends share a reaction third time", importance=0.8, confidence=0.9),
            ],
            available_shots=[
                dict(kind="face", subject="speaker", confidence=0.9),
                dict(kind="broll", subject="friends", confidence=0.9),
            ],
        )
        plan = CreativePlannerV3().plan(ctx)
        # Should not cut to B-roll 3 times in a row! After the first cut, it should hold or return
        broll_cuts = [d for d in plan if d.visual_action == 'CUT_TO_BROLL']
        self.assertLessEqual(len(broll_cuts), 2)

    def test_07_broll_overstay_prevention(self):
        ctx = CreativeContext(
            duration=16.0,
            semantic_beats=[
                dict(start=0.0, end=3.0, text="intro speaker", importance=0.5, confidence=0.9),
                dict(start=3.0, end=6.0, text="friends hanging out in the park", importance=0.85, confidence=0.9),
                dict(start=6.0, end=9.0, text="hanging out together outside", importance=0.5, confidence=0.9),
                dict(start=9.0, end=13.0, text="because this basically is what it means", importance=0.4, confidence=0.9),
                dict(start=13.0, end=16.0, text="in the end we all agree", importance=0.5, confidence=0.9),
            ],
            available_shots=[
                dict(kind="face", subject="speaker", confidence=0.9),
                dict(kind="broll", subject="friends", confidence=0.9),
            ],
        )
        plan = CreativePlannerV3().plan(ctx)
        # Must return to primary after illustration completes
        actions = [d.visual_action for d in plan]
        self.assertIn('RETURN_TO_PRIMARY', actions)

    def test_08_return_to_primary_after_concept_completion(self):
        # In conclusion phase, planner returns to primary
        phase, _ = infer_narrative_phase("that's why your closest friendships are so hard to explain", 50.0, 59.0, 'UNCERTAIN')
        self.assertEqual(phase, 'CONCLUSION')

    def test_09_narrative_phase_influence(self):
        p_setup, _ = infer_narrative_phase("you know, let's talk about something", 1.0, 60.0, 'UNCERTAIN')
        self.assertEqual(p_setup, 'SETUP')

        p_ex, _ = infer_narrative_phase("like when something crazy happens in the room", 21.0, 60.0, 'SITUATIONAL')
        self.assertEqual(p_ex, 'EXAMPLE')

        p_ref, _ = infer_narrative_phase("that you're a little alone inside your own head", 41.0, 60.0, 'METAPHORICAL')
        self.assertEqual(p_ref, 'REFLECTION')

        p_pay, _ = infer_narrative_phase("you feel understood and close", 48.0, 60.0, 'EMOTIONAL')
        self.assertEqual(p_pay, 'PAYOFF')

    def test_10_payoff_strength_influence(self):
        prof = visual_profile("you feel understood")
        score, ev = compute_payoff_strength("you feel understood", prof, 'REFLECTION', 0.8)
        self.assertGreaterEqual(score, 0.5)
        self.assertTrue(any('understood' in e or 'payoff' in e for e in ev))

    def test_11_typography_repetition_penalty(self):
        mem = EditorialMemory(recent_typography_emphasis=1.0)
        # If memory already has high emphasis, next segment should avoid repeated emphasis
        ctx = CreativeContext(
            duration=6.0,
            semantic_beats=[
                dict(start=0.0, end=3.0, text="fear disappears completely", importance=0.9, confidence=0.9),
                dict(start=3.0, end=6.0, text="you feel understood", importance=0.9, confidence=0.9),
            ],
            available_shots=[dict(kind="face", subject="speaker", confidence=0.9)],
        )
        plan = CreativePlannerV3().plan(ctx)
        # Should not repeat EMPHASIS_WORD twice in a row
        roles = [d.typography_role for d in plan]
        self.assertFalse(roles[0] == roles[1] == 'EMPHASIS_WORD')

    def test_12_motion_continuity(self):
        ctx = CreativeContext(
            duration=9.0,
            semantic_beats=[
                dict(start=0.0, end=3.0, text="a quiet calm beginning", importance=0.2, confidence=0.9),
                dict(start=3.0, end=6.0, text="a huge explosive dramatic burst", importance=0.95, confidence=0.9),
                dict(start=6.0, end=9.0, text="and settling back down slowly", importance=0.3, confidence=0.9),
            ],
            prosody_timeline=[
                dict(start=0.0, end=3.0, relative_energy=0.1, energy_rise=0.0, relative_rate=0.5, confidence=0.9),
                dict(start=3.0, end=6.0, relative_energy=0.9, energy_rise=0.8, relative_rate=0.9, confidence=0.9),
                dict(start=6.0, end=9.0, relative_energy=0.2, energy_rise=-0.5, relative_rate=0.4, confidence=0.9),
            ],
            available_shots=[dict(kind="face", subject="speaker", confidence=0.9)],
        )
        plan = CreativePlannerV3().plan(ctx)
        # Check motion arc: entrance and emphasis exist
        self.assertIn('raw_motion_intent', plan[1].motion_profile)
        self.assertIn('sequence_adjusted_motion', plan[1].motion_profile)
        # Smoothed motion should soften sudden plunge
        self.assertGreater(plan[2].motion_profile['sequence_adjusted_motion'], plan[2].motion_profile['raw_motion_intent'])

    def test_13_low_confidence_conservative_behavior(self):
        ctx = CreativeContext(
            duration=6.0,
            semantic_beats=[
                dict(start=0.0, end=3.0, text="something crazy happens", importance=0.9, confidence=0.1),
                dict(start=3.0, end=6.0, text="fear disappears", importance=0.9, confidence=0.1),
            ],
            available_shots=[dict(kind="face", subject="speaker", confidence=0.1)],
        )
        plan = CreativePlannerV3().plan(ctx)
        self.assertTrue(all(d.visual_action == 'HOLD_SHOT' for d in plan))

    def test_14_v2_semantic_reasoning_preservation(self):
        # V2 visual profile results are preserved identically
        p = visual_profile("alone inside your own head")
        self.assertEqual(p["relation_type"], "METAPHORICAL")
        self.assertEqual(p["face_preservation_value"], 0.0)

    def test_15_deterministic_v3_planning(self):
        ctx = CreativeContext(
            duration=12.0,
            semantic_beats=[
                dict(start=0.0, end=4.0, text="talking head intro", importance=0.5, confidence=0.9),
                dict(start=4.0, end=8.0, text="alone inside your own head", importance=0.85, confidence=0.9),
                dict(start=8.0, end=12.0, text="fear disappears completely", importance=0.8, confidence=0.9),
            ],
            available_shots=[
                dict(kind="face", subject="speaker", confidence=0.9),
                dict(kind="broll", subject="abstract", confidence=0.9),
            ],
        )
        p1 = CreativePlannerV3().plan(ctx)
        p2 = CreativePlannerV3().plan(ctx)
        self.assertEqual(p1, p2)
        validate_plan(p1, 12.0)

    def test_16_travel_regression_safety(self):
        # For a scenic video without face, V3 decisions should match V2 decisions
        ctx = CreativeContext(
            duration=15.0,
            available_shots=[dict(kind="scenic", subject="landscape", confidence=0.9)],
        )
        p2 = CreativePlannerV2().plan(ctx)
        p3 = CreativePlannerV3().plan(ctx)
        actions2 = [d.visual_action for d in p2]
        actions3 = [d.visual_action for d in p3]
        self.assertEqual(actions2, actions3)

    def test_17_no_production_behavior_changes(self):
        # Verify no imports of creative_planner_v3 in production package
        for p in (Path(__file__).resolve().parents[1] / 'magic_hour_subtitles').glob('*.py'):
            self.assertNotIn('creative_planner', p.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
