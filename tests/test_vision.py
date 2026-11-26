import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from facegate.vision import Vision, head_angles


def detection(x, y, width, height, score=0.95):
    return [
        x,
        y,
        width,
        height,
        x + width * 0.3,
        y + height * 0.35,
        x + width * 0.7,
        y + height * 0.35,
        x + width * 0.5,
        y + height * 0.55,
        x + width * 0.3,
        y + height * 0.72,
        x + width * 0.7,
        y + height * 0.72,
        score,
    ]


def mesh(x, y, width, height):
    return [
        SimpleNamespace(x=px / 640, y=py / 480)
        for px, py in ((x, y), (x + width * 0.5, y + height * 0.55), (x + width, y + height))
    ]


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.vision = Vision.__new__(Vision)
        self.vision.reset()
        self.vision.detector = Mock()
        self.vision.landmarker = Mock()
        self.vision.embedding = Mock(return_value=np.eye(128)[0])
        self.vision.spoof_region = Mock(return_value=None)
        self.vision.live_score = Mock(return_value=0.95)
        self.camera_frame = np.random.default_rng(10).integers(
            55, 185, (480, 640, 3), dtype=np.uint8
        )
        self.primary = detection(210, 110, 180, 210)
        self.primary_mesh = mesh(223, 112, 155, 204)

    def set_detections(self, faces, meshes):
        self.vision.detector.detect.return_value = 1, np.asarray(faces, dtype=np.float32)
        self.vision.landmarker.detect.return_value = SimpleNamespace(
            face_landmarks=meshes,
            face_blendshapes=[
                [SimpleNamespace(category_name="jawOpen", score=0.10)] for _ in meshes
            ],
            facial_transformation_matrixes=[np.eye(4) for _ in meshes],
        )

    def test_overlapping_detections_and_tiny_candidates_count_as_one_face(self):
        self.set_detections(
            [self.primary, detection(235, 116, 159, 195, 0.91), detection(510, 92, 28, 29, 0.92)],
            [mesh(235, 115, 150, 200), self.primary_mesh],
        )
        observed = self.vision.inspect(self.camera_frame)
        self.assertFalse(observed.issue)
        self.assertIsNotNone(observed.embedding)

    def test_single_detector_artifact_does_not_count_as_a_second_face(self):
        for faces, meshes in (
            ([self.primary, detection(460, 110, 92, 103)], [self.primary_mesh]),
            ([self.primary], [self.primary_mesh, mesh(475, 111, 90, 102)]),
        ):
            with self.subTest(yunet=len(faces), mediapipe=len(meshes)):
                self.vision.reset()
                self.set_detections(faces, meshes)
                self.assertFalse(self.vision.inspect(self.camera_frame).issue)

    def test_two_detectors_confirm_a_distinct_second_face(self):
        extra = detection(460, 110, 92, 103)
        extra_mesh = mesh(475, 111, 90, 102)
        self.set_detections([self.primary, extra], [self.primary_mesh, extra_mesh])
        self.assertEqual(self.vision.inspect(self.camera_frame).issue, "multiple")
        self.vision.reset()
        self.set_detections([self.primary, extra], [self.primary_mesh])
        self.vision.spoof_region.return_value = extra[:4]
        self.assertEqual(self.vision.inspect(self.camera_frame).issue, "multiple")

    def test_close_but_changed_frames_are_processed_and_exact_copies_are_skipped(self):
        self.set_detections([self.primary], [self.primary_mesh])
        self.assertFalse(self.vision.inspect(self.camera_frame).issue)
        changed = self.camera_frame.copy()
        changed[0, 0, 0] += 1
        self.assertFalse(self.vision.inspect(changed).issue)
        self.assertEqual(self.vision.inspect(changed.copy()).issue, "frame")

    def test_gesture_frame_is_processed_without_running_unused_passive_models(self):
        self.set_detections([self.primary], [self.primary_mesh])
        observation = self.vision.inspect(self.camera_frame, check_pad=False)
        self.assertIsNotNone(observation.embedding)
        self.assertIsNone(observation.pad)
        self.vision.live_score.assert_not_called()

    def test_downward_pitch_and_mirrored_turn_have_the_expected_sign(self):
        rotation = np.eye(4)
        rotation[:3, 2] = (0.3, -0.4, 0.85)
        yaw, pitch = head_angles(rotation)
        self.assertLess(yaw, 0)
        self.assertLess(pitch, 0)


if __name__ == "__main__":
    unittest.main()
