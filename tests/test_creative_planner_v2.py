"""Unit tests for CreativePlannerV2."""

import unittest
from scripts.creative_planner_v2 import (
    CreativePlannerV2,
    visual_profile,
    RELATION_TYPES,
)
from scripts.creative_planner import CreativeContext, validate_plan


class CreativePlannerV2Tests(unittest.TestCase):
    def test_relation_types_constants(self):
        self.assertIn("LITERAL", RELATION_TYPES)
        self.assertIn("SITUATIONAL", RELATION_TYPES)
        self.assertIn("METAPHORICAL", RELATION_TYPES)
        self.assertIn("EMOTIONAL", RELATION_TYPES)
        self.assertIn("ABSTRACT_NONVISUAL", RELATION_TYPES)
        self.assertIn("UNCERTAIN", RELATION_TYPES)

    def test_literal_classification(self):
        p = visual_profile("typing on a laptop")
        self.assertEqual(p["relation_type"], "LITERAL")
        self.assertGreater(p["visualizability"], 0.7)

    def test_situational_classification(self):
        p1 = visual_profile("something crazy happens in the room")
        self.assertEqual(p1["relation_type"], "SITUATIONAL")
        p2 = visual_profile("someone reacts to something exactly as you do")
        self.assertEqual(p2["relation_type"], "SITUATIONAL")

    def test_metaphorical_classification(self):
        p = visual_profile("alone inside your own head")
        self.assertEqual(p["relation_type"], "METAPHORICAL")
        self.assertGreater(p["emotional_externalization"], 0.8)
        self.assertEqual(p["face_preservation_value"], 0.0)

    def test_emotional_release_classification(self):
        p = visual_profile("the fear disappears")
        self.assertEqual(p["relation_type"], "EMOTIONAL")
        self.assertGreater(p["emotional_externalization"], 0.7)
        self.assertEqual(p["face_preservation_value"], 0.0)

    def test_emotional_first_person_keeps_face(self):
        p = visual_profile("I felt scared and terrified")
        self.assertEqual(p["relation_type"], "EMOTIONAL")
        # Confessional personal emotional: face is preserved
        self.assertGreater(p["face_preservation_value"], 0.5)

    def test_abstract_nonvisual_classification(self):
        p = visual_profile("basically it actually is what it means")
        self.assertEqual(p["relation_type"], "ABSTRACT_NONVISUAL")
        self.assertLess(p["visualizability"], 0.3)

    def test_plan_validity_and_determinism(self):
        ctx = CreativeContext(
            duration=12.0,
            semantic_beats=[
                dict(start=0.0, end=3.0, text="intro talking head", importance=0.5, confidence=0.9),
                dict(start=3.0, end=6.0, text="alone inside your own head", importance=0.85, confidence=0.9),
                dict(start=6.0, end=9.0, text="the fear disappears completely", importance=0.8, confidence=0.9),
                dict(start=9.0, end=12.0, text="basically it actually is what it means", importance=0.4, confidence=0.9),
            ],
            available_shots=[
                dict(kind="face", subject="speaker", confidence=0.9),
                dict(kind="broll", subject="friends", confidence=0.9),
            ],
        )
        planner = CreativePlannerV2()
        plan1 = planner.plan(ctx)
        plan2 = planner.plan(ctx)
        self.assertEqual(len(plan1), 4)
        self.assertEqual(plan1, plan2)
        validate_plan(plan1, 12.0)

    def test_broll_cut_triggered_on_metaphorical(self):
        ctx = CreativeContext(
            duration=8.0,
            semantic_beats=[
                dict(start=0.0, end=3.0, text="intro talking about life", importance=0.5, confidence=0.9),
                dict(start=3.0, end=7.0, text="trapped inside your own head", importance=0.85, confidence=0.9),
            ],
            available_shots=[
                dict(kind="face", subject="speaker", confidence=0.9),
                dict(kind="broll", subject="abstract", confidence=0.9),
            ],
        )
        plan = CreativePlannerV2().plan(ctx)
        self.assertEqual(plan[1].visual_action, "CUT_TO_BROLL")
        self.assertTrue(plan[1].broll_intent["should_use"])
        self.assertEqual(plan[1].score_components["relation_type"], "METAPHORICAL")


if __name__ == "__main__":
    unittest.main()
