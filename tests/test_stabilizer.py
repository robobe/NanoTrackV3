import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from nanotrack import NanoTrackORT
from nanotrack_tools.evaluate_purdue import SequenceTracker
from nanotrack.stabilizer import Stabilizer, project_box


class StabilizerTests(unittest.TestCase):
    def test_estimates_current_to_previous_and_rejects_blank(self):
        gray = np.random.default_rng(4).integers(0, 256, (240, 320), dtype=np.uint8)
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        transform = np.array([[1, .003, 7], [-.002, 1, -5], [1e-5, -1e-5, 1]])
        moved = cv2.warpPerspective(image, transform, (320, 240))
        estimator = Stabilizer()
        self.assertIsNone(estimator.update(image))
        matrix = estimator.update(moved, [(90, 80, 40, 30)])
        self.assertIsNotNone(matrix)
        expected = project_box((80, 70, 50, 40), np.linalg.inv(transform))
        np.testing.assert_allclose(project_box((80, 70, 50, 40), matrix), expected, atol=1)
        estimator = Stabilizer()
        self.assertIsNone(estimator.update(np.zeros_like(image)))
        self.assertIsNone(estimator.update(np.zeros_like(image)))

    def test_inverse_maps_prediction_back_to_current_frame(self):
        tracker = NanoTrackORT()
        frame = np.zeros((240, 320, 3), np.uint8)
        tracker.init(frame, (80, 70, 50, 40))
        logits = np.zeros((1, 2, 15, 15), np.float32)
        distances = np.full((1, 4, 15, 15), 25, np.float32)
        with patch.object(tracker, "_run_head", return_value=(logits, distances)):
            reference = tracker.update(frame, homography=None)[1]
            tracker.init(frame, (80, 70, 50, 40))
            shifted = tracker.update(frame, homography=[[1, 0, -12], [0, 1, 7], [0, 0, 1]])[1]
        np.testing.assert_allclose(np.subtract(shifted, reference), [12, -7, 0, 0], atol=1e-8)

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
