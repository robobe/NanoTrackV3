import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from nanotrack import NanoTrackORT
from nanotrack import parameters as params
from nanotrack_tools.evaluate_purdue import SequenceTracker
from nanotrack.stabilizer import Stabilizer, project_center


class StabilizerTests(unittest.TestCase):
    def test_search_center_helper_falls_back_for_invalid_projection(self):
        center = np.array([80., 70.])
        boundary = np.array([320, 240])
        translated = NanoTrackORT._calculate_search_center(
            center, np.array([[1, 0, -12], [0, 1, 7], [0, 0, 1.]]), boundary)
        np.testing.assert_allclose(translated, [92, 63])
        np.testing.assert_array_equal(
            NanoTrackORT._calculate_search_center(center, np.zeros((3, 3)), boundary), center)
        np.testing.assert_array_equal(
            NanoTrackORT._calculate_search_center(center, np.array([[1, 0, 400], [0, 1, 0], [0, 0, 1.]]), boundary), center)

    def test_corner_refresh_after_interval_and_failed_flow(self):
        frame = np.random.default_rng(3).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        estimator = Stabilizer()
        with patch.object(params, "MOTION_CORNER_REFRESH_INTERVAL", 3), \
                patch.object(cv2, "goodFeaturesToTrack", wraps=cv2.goodFeaturesToTrack) as detect:
            estimator.update(frame)
            for _ in range(3):
                self.assertIsNotNone(estimator.update(frame))
            self.assertEqual(detect.call_count, 1)
            self.assertIsNotNone(estimator.update(frame))
            self.assertEqual(detect.call_count, 2)
            with patch.object(cv2, "calcOpticalFlowPyrLK", return_value=(None, None, None)):
                self.assertIsNone(estimator.update(frame))
            self.assertIsNotNone(estimator.update(frame))
            self.assertEqual(detect.call_count, 3)

    def test_estimates_current_to_previous_and_rejects_blank(self):
        gray = np.random.default_rng(4).integers(0, 256, (240, 320), dtype=np.uint8)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        transform = np.array([[1, .003, 7], [-.002, 1, -5], [1e-5, -1e-5, 1]])
        moved = cv2.warpPerspective(image, transform, (320, 240))
        estimator = Stabilizer()
        self.assertIsNone(estimator.update(image))
        matrix = estimator.update(moved, [(90, 80, 40, 30)])
        self.assertIsNotNone(matrix)
        previous = np.array([80., 70., 1.])
        current = transform @ previous
        np.testing.assert_allclose(project_center(previous[:2], matrix), current[:2] / current[2], atol=1)
        estimator = Stabilizer()
        self.assertIsNone(estimator.update(np.zeros_like(image)))
        self.assertIsNone(estimator.update(np.zeros_like(image)))

    def test_homography_moves_search_center_without_changing_box_size(self):
        tracker = NanoTrackORT()
        frame = np.zeros((240, 320, 3), np.uint8)
        box = (80, 70, 50, 40)
        tracker.init(frame, box)
        previous = tracker.center_pos.copy()
        logits = np.zeros((1, 2, 15, 15), np.float32)
        distances = np.full((1, 4, 15, 15), 25, np.float32)
        distances[:, 2] += 10
        cases = (
            ("translation", [[1, 0, 12], [0, 1, -7], [0, 0, 1]], True),
            ("rotation", [[np.cos(.1), -np.sin(.1), 0], [np.sin(.1), np.cos(.1), 0], [0, 0, 1]], True),
            ("perspective", [[1, 0, 0], [0, 1, 0], [.001, -.0005, 1]], True),
            ("outside", [[1, 0, 400], [0, 1, 0], [0, 0, 1]], False),
        )
        with patch.object(tracker, "_run_head", return_value=(logits, distances)), \
                patch.object(tracker, "_crop", wraps=tracker._crop) as crop:
            reference = tracker.update(frame, homography=None)[1]
            for name, forward, accepted in cases:
                with self.subTest(name=name):
                    tracker.init(frame, box)
                    result = tracker.update(frame, homography=np.linalg.inv(forward))[1]
                    point = np.asarray(forward) @ [*previous, 1]
                    center = point[:2] / point[2] if accepted else previous
                    np.testing.assert_allclose(crop.call_args.args[1], center)
                    np.testing.assert_allclose(np.subtract(result, reference),
                                               [*(center - previous), 0, 0], atol=1e-8)
            tracker.init(frame, box)
            self.assertEqual(tracker.update(frame, homography=np.zeros((3, 3)))[1], reference)
            tracker.stabilize = False
            tracker.init(frame, box)
            self.assertEqual(tracker.update(frame, homography=np.linalg.inv(cases[0][1]))[1], reference)

    def test_sequence_shares_one_estimate_for_multiple_targets(self):
        estimator = Mock()
        estimator.update.return_value = np.eye(3)
        sequence = SequenceTracker(None, stabilizer=estimator)
        for identity in (1, 2):
            target = Mock(bbox=(10, 10, 20, 20), geometry_frame=1)
            target.update.return_value = (True, target.bbox, 1.0)
            sequence.targets[identity] = target
        frame = np.zeros((60, 60, 3), np.uint8)
        sequence.step(frame, 2, {}, 1 / 30)
        self.assertEqual(estimator.update.call_count, 1)
        for target in sequence.targets.values():
            target.update.assert_called_once_with(
                frame, dt=1 / 30, homography=estimator.update.return_value, frame_no=2)
