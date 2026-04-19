from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anti_glare.detection.bright_spot import detect_bright_spot, detect_bright_spots
from anti_glare.detection.eye_center import detect_eye_center


def _nearest_distance(point: np.ndarray, detections: list[np.ndarray]) -> float:
    if not detections:
        return float("inf")
    return float(min(np.linalg.norm(point - item) for item in detections))


class DetectionAlgorithmTests(unittest.TestCase):
    def test_face_assisted_eye_center_prefers_eye_band_over_forehead(self) -> None:
        image = np.full((240, 320, 3), 170, dtype=np.uint8)
        face_bbox = (60, 30, 200, 180)

        # Simulate dark forehead/hair area that used to attract naive "darkest" methods.
        cv2.rectangle(image, (70, 40), (250, 85), (40, 40, 40), thickness=-1)
        # Simulate two darker eye regions lower in the face.
        cv2.circle(image, (125, 120), 16, (20, 20, 20), thickness=-1)
        cv2.circle(image, (195, 120), 16, (20, 20, 20), thickness=-1)

        cfg = {
            "kind": "eye",
            "method": "face_assisted",
            "clahe": False,
            "blur_ksize": 3,
        }

        with patch("anti_glare.detection.eye_center._detect_face_bbox", return_value=face_bbox):
            with patch("anti_glare.detection.eye_center._detect_eyes_with_cascade", return_value=None):
                detection = detect_eye_center(image, cfg)

        self.assertTrue(detection.success)
        self.assertIsNotNone(detection.point)
        assert detection.point is not None
        expected_eye_y_min = face_bbox[1] + 0.34 * face_bbox[3]
        expected_eye_y_max = face_bbox[1] + 0.70 * face_bbox[3]
        self.assertGreater(float(detection.point[1]), expected_eye_y_min)
        self.assertLess(float(detection.point[1]), expected_eye_y_max)

    def test_multi_light_detection_returns_multiple_points(self) -> None:
        image = np.zeros((220, 320, 3), dtype=np.uint8)
        expected = [np.array([60.0, 90.0]), np.array([160.0, 100.0]), np.array([260.0, 110.0])]
        for center in expected:
            cv2.circle(image, tuple(center.astype(int)), 10, (255, 255, 255), thickness=-1)
        image = cv2.GaussianBlur(image, (9, 9), 1.2)

        cfg = {
            "method": "clahe_multi",
            "clahe": False,
            "blur_ksize": 3,
            "threshold": 165,
            "adaptive_threshold": False,
            "min_area": 20,
            "max_area": 2000,
            "min_aspect_ratio": 0.2,
            "max_aspect_ratio": 5.0,
            "morph_kernel": 3,
            "morph_iterations": 1,
            "max_candidates": 8,
            "max_peaks_per_component": 3,
            "min_peak_distance_px": 6.0,
            "peak_kernel": 7,
            "peak_window_radius": 8,
            "peak_relative_threshold": 0.88,
        }
        detections = detect_bright_spots(image, cfg)
        points = [np.asarray(item.point, dtype=np.float64) for item in detections if item.success and item.point is not None]
        self.assertGreaterEqual(len(points), 3)
        for target in expected:
            self.assertLess(_nearest_distance(target, points), 16.0)

    def test_single_component_with_two_peaks_is_split(self) -> None:
        image = np.zeros((180, 240, 3), dtype=np.uint8)
        cv2.rectangle(image, (70, 60), (170, 120), (185, 185, 185), thickness=-1)
        cv2.circle(image, (95, 90), 8, (255, 255, 255), thickness=-1)
        cv2.circle(image, (145, 90), 8, (255, 255, 255), thickness=-1)
        image = cv2.GaussianBlur(image, (7, 7), 1.0)

        cfg = {
            "method": "clahe_multi",
            "clahe": False,
            "threshold": 175,
            "adaptive_threshold": False,
            "min_area": 30,
            "max_area": 6000,
            "min_aspect_ratio": 0.2,
            "max_aspect_ratio": 6.0,
            "morph_kernel": 3,
            "morph_iterations": 1,
            "max_candidates": 6,
            "max_peaks_per_component": 4,
            "min_peak_distance_px": 10.0,
            "peak_kernel": 7,
            "peak_relative_threshold": 0.85,
            "peak_window_radius": 8,
        }
        detections = detect_bright_spots(image, cfg)
        points = [np.asarray(item.point, dtype=np.float64) for item in detections if item.success and item.point is not None]
        self.assertGreaterEqual(len(points), 2)
        self.assertLess(_nearest_distance(np.array([95.0, 90.0]), points), 15.0)
        self.assertLess(_nearest_distance(np.array([145.0, 90.0]), points), 15.0)

        best = detect_bright_spot(image, cfg)
        self.assertTrue(best.success)
        self.assertIsNotNone(best.point)

    def test_local_contrast_detects_spot_in_bright_ambient_scene(self) -> None:
        h, w = 240, 360
        x = np.linspace(0, 1, w, dtype=np.float64).reshape(1, -1)
        y = np.linspace(0, 1, h, dtype=np.float64).reshape(-1, 1)
        ambient = 206.0 + 28.0 * x + 20.0 * y
        image = np.repeat(ambient[:, :, None], 3, axis=2).astype(np.uint8)

        targets = [np.array([95.0, 120.0]), np.array([265.0, 135.0])]
        for target in targets:
            cv2.circle(image, tuple(target.astype(int)), 7, (255, 255, 255), thickness=-1)
        image = cv2.GaussianBlur(image, (7, 7), 1.1)

        cfg = {
            "method": "clahe_multi",
            "clahe": False,
            "blur_ksize": 3,
            "threshold": 240,
            "adaptive_threshold": True,
            "adaptive_percentile": 99.3,
            "local_contrast": True,
            "contrast_kernel": 33,
            "contrast_threshold": 7,
            "contrast_adaptive_threshold": True,
            "contrast_adaptive_percentile": 99.0,
            "min_response_peak": 6.0,
            "min_peak_to_mean_ratio": 1.05,
            "min_area": 12,
            "max_area": 2200,
            "min_aspect_ratio": 0.2,
            "max_aspect_ratio": 5.0,
            "morph_kernel": 3,
            "morph_iterations": 1,
            "max_candidates": 6,
            "max_peaks_per_component": 3,
            "min_peak_distance_px": 6.0,
            "peak_kernel": 7,
            "peak_window_radius": 8,
            "peak_relative_threshold": 0.85,
        }
        detections = detect_bright_spots(image, cfg)
        points = [np.asarray(item.point, dtype=np.float64) for item in detections if item.success and item.point is not None]
        self.assertGreaterEqual(len(points), 2)
        for target in targets:
            self.assertLess(_nearest_distance(target, points), 14.0)

    def test_local_contrast_avoids_false_positive_on_uniform_bright_background(self) -> None:
        image = np.full((180, 260, 3), 232, dtype=np.uint8)
        cfg = {
            "method": "clahe_multi",
            "clahe": False,
            "local_contrast": True,
            "contrast_kernel": 31,
            "contrast_threshold": 7,
            "contrast_adaptive_threshold": True,
            "contrast_adaptive_percentile": 99.0,
            "min_response_peak": 6.0,
            "min_peak_to_mean_ratio": 1.05,
            "min_area": 10,
            "max_area": 2000,
            "morph_kernel": 3,
            "morph_iterations": 1,
        }
        detections = detect_bright_spots(image, cfg)
        self.assertFalse(any(item.success for item in detections))


if __name__ == "__main__":
    unittest.main()
