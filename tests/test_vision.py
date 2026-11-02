from __future__ import annotations

import unittest
from types import SimpleNamespace

try:
    import cv2
    import numpy as np
except ImportError:
    raise unittest.SkipTest("cv2 not installed")

from magic_hour_subtitles.core.models import VisionConfig
from magic_hour_subtitles._1_understanding.vision import VisionAnalyzer, _extract_foreground_and_products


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


def _foreground_masks(result, width, height, dilation, classes, min_area_ratio, cv2, np):
    """Person, foreground, confidence and kind, with no product classes."""
    return _extract_foreground_and_products(
        result, width, height, dilation, classes, set(), min_area_ratio, cv2, np)[:4]


class ForegroundMaskTests(unittest.TestCase):
    def test_large_whitelisted_object_joins_foreground_but_not_person_map(self):
        masks = np.zeros((3, 10, 10), dtype=np.float32)
        masks[0, :3, :3] = 1.0       # person
        masks[1, 4:8, 4:8] = 1.0    # car
        masks[2, 7:10, :3] = 1.0    # dog (not whitelisted)

        person, foreground, confidence, kind = _foreground_masks(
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
        person, foreground, _confidence, kind = _foreground_masks(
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
        _person, foreground, _confidence, kind = _foreground_masks(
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


    def test_foreground_whitelist_is_conservative(self):
        self.assertEqual(
            VisionConfig().foreground_class_ids,
            (0, 1, 2, 3, 5, 7, 56),
        )

    def test_product_channels_and_boxes_extracted(self):
        from magic_hour_subtitles._1_understanding.vision import _extract_foreground_and_products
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
        from magic_hour_subtitles._1_understanding.vision import _extract_face_and_head_evidence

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

    def test_speaker_face_below_midpoint(self):
        """Speaker whose real face is below frame midpoint (e.g. y=120..140 in 200h) is fully preserved."""
        from magic_hour_subtitles._1_understanding.vision import _extract_face_and_head_evidence

        person_mask = np.zeros((200, 200), dtype=np.uint8)
        person_mask[110:190, 60:140] = 255  # Person in lower half of frame

        class FakeYuNetLow:
            def setInputSize(self, size): pass
            def detect(self, img):
                # Face at y=120..140, x=85..115 (below frame midpoint 100)
                detections = np.array([
                    [85.0, 120.0, 30.0, 25.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.95]
                ], dtype=np.float32)
                return 1, detections

        reduced_bgr = np.zeros((200, 200, 3), dtype=np.uint8)
        face_mask, protected_boxes = _extract_face_and_head_evidence(
            reduced_bgr, person_mask, FakeYuNetLow(), 0.70, 0.20, 0.30, cv2, np
        )
        # Real face must be preserved at y=125, x=100
        self.assertEqual(face_mask[125, 100], 255)
        self.assertEqual(len(protected_boxes), 1)
        self.assertGreater(protected_boxes[0][1], 0.50)  # y0 > 0.50 preserved

    def test_seated_cropped_person_no_face(self):
        """Seated person whose upper body starts at y=110 (below midpoint) with no YuNet face still gets head fallback."""
        from magic_hour_subtitles._1_understanding.vision import _extract_face_and_head_evidence

        person_mask = np.zeros((200, 200), dtype=np.uint8)
        person_mask[110:195, 60:140] = 255  # Topmost component starts at y=110

        class NoFaceDetector:
            def setInputSize(self, size): pass
            def detect(self, img): return 0, None

        reduced_bgr = np.zeros((200, 200, 3), dtype=np.uint8)
        face_mask, protected_boxes = _extract_face_and_head_evidence(
            reduced_bgr, person_mask, NoFaceDetector(), 0.70, 0.20, 0.30, cv2, np
        )
        # Must be eligible for fallback because it's the topmost component of this subject
        self.assertEqual(len(protected_boxes), 1)
        # Upper head fallback covers top 40% of component (y=110..144)
        self.assertGreater(face_mask[120, 100], 200)
        # Lower torso (y=180) is NOT face
        self.assertEqual(face_mask[180, 100], 0)

    def test_disconnected_arm_knee_below_torso_no_face(self):
        """Torso component is above arm/knee; torso receives head fallback, arm/knee is disqualified."""
        from magic_hour_subtitles._1_understanding.vision import _extract_face_and_head_evidence

        person_mask = np.zeros((200, 200), dtype=np.uint8)
        person_mask[20:100, 60:140] = 255   # Torso component (y: 20..100)
        person_mask[130:180, 70:130] = 255  # Disconnected lower limb/knee (y: 130..180)

        class NoFaceDetector:
            def setInputSize(self, size): pass
            def detect(self, img): return 0, None

        reduced_bgr = np.zeros((200, 200, 3), dtype=np.uint8)
        face_mask, protected_boxes = _extract_face_and_head_evidence(
            reduced_bgr, person_mask, NoFaceDetector(), 0.70, 0.20, 0.30, cv2, np
        )
        # Only ONE head box should exist (for the topmost torso), NOT for the knee/arm
        self.assertEqual(len(protected_boxes), 1)
        self.assertLess(protected_boxes[0][1], 0.25)  # Box corresponds to upper torso (y=20)
        # Lower limb at y=150 must have NO face mask
        self.assertEqual(face_mask[150, 100], 0)

    def test_real_face_plus_disconnected_lower_component(self):
        """Tom Holland reproduction: Real face at top, disconnected lap/knee at bottom.
        Real face is preserved; lower component produces ZERO false head boxes.
        """
        from magic_hour_subtitles._1_understanding.vision import _extract_face_and_head_evidence

        person_mask = np.zeros((200, 200), dtype=np.uint8)
        person_mask[10:110, 40:110] = 255   # Main upper body
        person_mask[130:175, 80:150] = 255  # Disconnected arm/knee on table/couch

        class FakeYuNetTop:
            def setInputSize(self, size): pass
            def detect(self, img):
                # Face at y=15..45, x=55..95
                detections = np.array([
                    [55.0, 15.0, 40.0, 30.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.95]
                ], dtype=np.float32)
                return 1, detections

        reduced_bgr = np.zeros((200, 200, 3), dtype=np.uint8)
        face_mask, protected_boxes = _extract_face_and_head_evidence(
            reduced_bgr, person_mask, FakeYuNetTop(), 0.70, 0.20, 0.30, cv2, np
        )
        # Exactly ONE face box (the real YuNet face at top)
        self.assertEqual(len(protected_boxes), 1)
        # Disconnected lower component must NOT have face_mask
        self.assertEqual(face_mask[150, 110], 0)
        self.assertEqual(face_mask[160, 110], 0)

    def test_derive_upper_person_region_uint8(self):
        from magic_hour_subtitles._1_understanding.vision import derive_upper_person_region
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 30:70] = 255
        result = derive_upper_person_region(mask)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (100, 100))
        self.assertGreater(result[30, 50], 0)
        self.assertEqual(result[0, 0], 0)

    def test_derive_upper_person_region_float(self):
        from magic_hour_subtitles._1_understanding.vision import derive_upper_person_region
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[20:80, 30:70] = 1.0
        result = derive_upper_person_region(mask)
        self.assertEqual(result.dtype, np.float32)
        self.assertEqual(result.shape, (100, 100))
        self.assertGreater(result[30, 50], 0.0)
        self.assertEqual(result[0, 0], 0.0)


if __name__ == "__main__":
    unittest.main()

def test_existing_landmarks_resolve_coarse_screen_facing_not_gaze():
    from magic_hour_subtitles._1_understanding.vision import _face_facing_direction
    # Box, right eye, left eye, nose, mouth corners, detector confidence.
    row = [0,0,100,100,30,30,70,30,50,50,40,70,60,70,.95]
    assert _face_facing_direction(row, 100, 100) == 'front'
    row[8] = 62
    assert _face_facing_direction(row, 100, 100) == 'right'
    row[8] = 38
    assert _face_facing_direction(row, 100, 100) == 'left'
    row[8] = float('nan')
    assert _face_facing_direction(row, 100, 100) == 'front'


def test_prediction_runs_once_per_sampled_frame_and_cache_skips_inference(tmp_path):
    from unittest.mock import Mock, patch
    from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisCache
    from magic_hour_subtitles.core.models import VideoInfo, resolve_bundled_reference

    source = tmp_path / 'source.mp4'
    source.write_bytes(b'synthetic source identity')
    video = VideoInfo(32, 32, 4., 1.)
    config = VisionConfig(device='cpu', face_detection=False, analysis_fps=2.,
                          long_side=32, map_long_side=16)
    capture = Mock()
    capture.isOpened.return_value = True
    index = [-1]

    def read():
        index[0] += 1
        return (True, np.zeros((32, 32, 3), np.uint8)) if index[0] < 4 else (False, None)

    capture.read.side_effect = read
    capture.get.side_effect = lambda prop: 4. if prop == cv2.CAP_PROP_FPS else index[0] * 250.
    model = Mock()
    model.predict.return_value = [fake_result(np.zeros((0, 32, 32)), [], [])]
    analyzer = VisionAnalyzer(config, analysis_cache=AnalysisCache(tmp_path / 'cache'))
    with patch('cv2.VideoCapture', return_value=capture), \
         patch('ultralytics.YOLO', return_value=model) as load_model:
        frames = analyzer.analyze(source, video)
        assert [frame.timestamp for frame in frames] == [0., .5]
        assert model.predict.call_count == len(frames) == 2
        # Local weights in assets/models are preferred to a name YOLO would download.
        load_model.assert_called_once_with(resolve_bundled_reference(config.model_name))
        capture.release.assert_called_once()
        assert analyzer.analyze(source, video) == frames
        assert analyzer.cache_hit
        assert model.predict.call_count == 2
        assert load_model.call_count == 1


def test_head_pose_uses_frame_intrinsics_for_projected_yaw_roll_and_translation():
    import cv2
    import numpy as np
    from magic_hour_subtitles._1_understanding.vision import _FACE_MODEL_3D, _face_facing_direction
    for scale in (1., .5):
        camera = np.array([[1280., 0., 640.], [0., 1280., 360.], [0., 0., 1.]])
        camera[:2] *= scale
        for yaw, expected in ((-25, 'right'), (0, 'front'), (25, 'left')):
            for roll in (-25, 0, 25):
                y, z = np.radians([yaw, roll])
                ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
                rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
                rotation, _ = cv2.Rodrigues(rz @ ry)
                for x in (-120., 0., 120.):
                    points, _ = cv2.projectPoints(_FACE_MODEL_3D, rotation, np.array([x, 20., 600.]), camera, None)
                    points = points.reshape(-1, 2)
                    low, high = points.min(axis=0), points.max(axis=0)
                    row = [*low, *(high-low), *points[[1, 2, 0, 3, 4]].ravel(), .95]
                    assert _face_facing_direction(row, int(1280*scale), int(720*scale)) == expected, (scale, yaw, roll, x)


def test_head_pose_invalid_landmarks_use_conservative_fallback():
    from magic_hour_subtitles._1_understanding.vision import _face_facing_direction
    assert _face_facing_direction([], 640, 360) == 'front'
    assert _face_facing_direction([0,0,100,100,30,30,30,30,50,50,40,70,60,70,.95], 640, 360) == 'front'



def test_head_pose_failed_fit_uses_roll_compensated_landmark_fallback(monkeypatch):
    import cv2
    import numpy as np
    from magic_hour_subtitles._1_understanding.vision import _face_facing_direction
    monkeypatch.setattr(cv2, 'solvePnP', lambda *a, **kw: (False, None, None))
    for angle in (-30, 0, 30):
        theta = np.radians(angle)
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        points = np.array([[30,30], [70,30], [62,50], [40,70], [60,70]]) @ rotation.T + [300,200]
        row = [200,100,300,300,*points.ravel(),.95]
        assert _face_facing_direction(row, 1280, 720) == 'right'
