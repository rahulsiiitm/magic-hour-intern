from __future__ import annotations

import inspect
import unittest
from types import SimpleNamespace

try:
    import cv2
    import numpy as np
except ImportError:
    raise unittest.SkipTest("cv2 not installed")

from src.core.models import VisionConfig
from src.vision import VisionAnalyzer, _combined_foreground_masks


class FakeTensor:
    def __init__(self, values) -> None:
        self.values = np.asarray(values)

    def __len__(self) -> int:
        return len(self.values)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


def fake_result(masks, classes, confidences):
    return SimpleNamespace(
        masks=SimpleNamespace(data=FakeTensor(masks)),
        boxes=SimpleNamespace(
            cls=FakeTensor(classes),
            conf=FakeTensor(confidences),
        ),
    )


class ForegroundMaskTests(unittest.TestCase):
    def test_large_whitelisted_object_joins_foreground_but_not_person_map(self):
        masks = np.zeros((3, 10, 10), dtype=np.float32)
        masks[0, :3, :3] = 1.0       # person
        masks[1, 4:8, 4:8] = 1.0    # car
        masks[2, 7:10, :3] = 1.0    # dog (not whitelisted)

        person, foreground, confidence, kind = _combined_foreground_masks(
            fake_result(masks, [0, 2, 16], [0.9, 0.8, 0.95]),
            10,
            10,
            0,
            set(VisionConfig().foreground_class_ids),
            0.01,
            cv2,
            np,
        )

        self.assertEqual(person[1, 1], 255)
        self.assertEqual(person[5, 5], 0)
        self.assertEqual(foreground[1, 1], 255)
        self.assertEqual(foreground[5, 5], 255)
        self.assertEqual(foreground[8, 1], 0)
        self.assertAlmostEqual(confidence, 0.9)
        self.assertEqual(kind, "mixed")

    def test_tiny_whitelisted_object_is_ignored(self):
        mask = np.zeros((1, 10, 10), dtype=np.float32)
        mask[0, 0, 0] = 1.0
        person, foreground, _confidence, kind = _combined_foreground_masks(
            fake_result(mask, [56], [0.9]),
            10,
            10,
            0,
            set(VisionConfig().foreground_class_ids),
            0.02,
            cv2,
            np,
        )
        self.assertFalse(np.any(person))
        self.assertFalse(np.any(foreground))
        self.assertEqual(kind, "none")

    def test_non_whitelisted_class_is_ignored(self):
        mask = np.ones((1, 10, 10), dtype=np.float32)
        _person, foreground, _confidence, kind = _combined_foreground_masks(
            fake_result(mask, [16], [0.9]),
            10,
            10,
            0,
            set(VisionConfig().foreground_class_ids),
            0.01,
            cv2,
            np,
        )
        self.assertFalse(np.any(foreground))
        self.assertEqual(kind, "none")

    def test_vision_analyzer_contains_one_model_prediction_call(self):
        source = inspect.getsource(VisionAnalyzer.analyze)
        self.assertEqual(source.count("model.predict("), 1)

    def test_foreground_whitelist_is_conservative(self):
        self.assertEqual(
            VisionConfig().foreground_class_ids,
            (0, 1, 2, 3, 5, 7, 56),
        )

    def test_product_channels_and_boxes_extracted(self):
        from src.vision import _extract_foreground_and_products
        # 1 person, 1 laptop (class 63)
        masks = np.zeros((2, 20, 20), dtype=np.float32)
        masks[0, 2:8, 2:8] = 1.0     # person
        masks[1, 10:16, 10:16] = 1.0  # laptop
        result = fake_result(masks, [0, 63], [0.95, 0.88])
        person, foreground, conf, kind, product, prod_boxes = _extract_foreground_and_products(
            result, 20, 20, 0,
            set(VisionConfig().foreground_class_ids),
            set(VisionConfig().product_class_ids),
            0.01, cv2, np,
        )
        self.assertEqual(person[4, 4], 255)
        self.assertEqual(product[12, 12], 255)
        self.assertEqual(kind, "mixed")
        self.assertEqual(len(prod_boxes), 1)
        self.assertAlmostEqual(prod_boxes[0][0], 10 / 20)
        self.assertAlmostEqual(prod_boxes[0][1], 10 / 20)

    def test_hybrid_face_matching_and_fallback(self):
        from src.vision import _extract_face_and_head_evidence

        # Create two people: Person A on left (x: 20..80, y: 20..180), Person B on right (x: 120..180, y: 20..180)
        person_mask = np.zeros((200, 200), dtype=np.uint8)
        person_mask[20:180, 20:80] = 255   # Person A
        person_mask[20:180, 120:180] = 255 # Person B

        # Mock YuNet detector that only detects Person A's face (around x: 40, y: 40, w: 20, h: 20)
        class FakeYuNet:
            def setInputSize(self, size):
                pass
            def detect(self, img):
                # [x, y, w, h, ..., score]
                detections = np.array([
                    [40.0, 40.0, 20.0, 20.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.95]
                ], dtype=np.float32)
                return 1, detections

        reduced_bgr = np.zeros((200, 200, 3), dtype=np.uint8)
        face_mask, protected_boxes = _extract_face_and_head_evidence(
            reduced_bgr, person_mask, FakeYuNet(), 0.70, 0.20, 0.30, cv2, np
        )

        # 1. Person A should have expanded YuNet box (fx=40-4=36, fy=40-6=34, x1=64, y1=66)
        self.assertEqual(face_mask[45, 50], 255)

        # 2. Person B had NO detected face, so conservative upper-person fallback must protect B's upper head
        # Person B is at y: 20..180, height 160. Upper 40% is y: 20..84.
        self.assertGreater(face_mask[45, 150], 200)
        # Person B's lower torso (y=150) should NOT be in face_mask
        self.assertEqual(face_mask[150, 150], 0)

        # 3. There should be protected boxes for both:
        # One from YuNet (Person A), one from upper-person fallback (Person B)
        self.assertEqual(len(protected_boxes), 2)


if __name__ == "__main__":
    unittest.main()
