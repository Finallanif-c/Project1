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
        }
        detections = detect_bright_spots(image, cfg)
        points = [np.asarray(item.point, dtype=np.float64) for item in detections if item.success and item.point is not None]
        self.assertGreaterEqual(len(points), 3)
        for target in expected:
            self.assertLess(_nearest_distance(target, points), 16.0)

    def test_single_component_with_two_peaks_returns_single_region_center(self) -> None:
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
        }
        detections = detect_bright_spots(image, cfg)
        points = [np.asarray(item.point, dtype=np.float64) for item in detections if item.success and item.point is not None]
        self.assertGreaterEqual(len(points), 1)
        self.assertLess(_nearest_distance(np.array([120.0, 90.0]), points), 16.0)

        best = detect_bright_spot(image, cfg)
        self.assertTrue(best.success)
        self.assertIsNotNone(best.point)
        bbox = best.debug.get("bbox")
        self.assertIsNotNone(bbox)
        if bbox is not None:
            self.assertGreater(int(bbox[2]), 40)
            self.assertGreater(int(bbox[3]), 20)

    def test_dual_threshold_roi_detects_spots_in_bright_ambient_scene(self) -> None:
        h, w = 240, 360
        x = np.linspace(0, 1, w, dtype=np.float64).reshape(1, -1)
        y = np.linspace(0, 1, h, dtype=np.float64).reshape(-1, 1)
        ambient = 206.0 + 28.0 * x + 20.0 * y
        image = np.repeat(ambient[:, :, None], 3, axis=2).astype(np.uint8)

        targets = [np.array([95.0, 120.0]), np.array([185.0, 135.0])]
        for target in targets:
            cv2.circle(image, tuple(target.astype(int)), 7, (255, 255, 255), thickness=-1)
        image = cv2.GaussianBlur(image, (7, 7), 1.1)

        cfg = {
            "method": "clahe_multi",
            "clahe": True,
            "clahe_clip_limit": 2.0,
            "clahe_grid_size": 8,
            "blur_ksize": 0,
            "base_threshold": 240,
            "sensitive_threshold": 210,
            "roi_right_ratio": 0.6,
            "min_area": 12,
            "max_area": 2200,
            "min_aspect_ratio": 0.2,
            "max_aspect_ratio": 6.0,
            "morph_kernel": 3,
            "morph_iterations": 1,
            "max_candidates": 6,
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
            "clahe": True,
            "base_threshold": 240,
            "sensitive_threshold": 210,
            "min_area": 10,
            "max_area": 2000,
            "morph_kernel": 3,
            "morph_iterations": 1,
        }
        detections = detect_bright_spots(image, cfg)
        self.assertFalse(any(item.success for item in detections))

    def test_watermark_crop_ignores_top_edge_glare(self) -> None:
        image = np.zeros((220, 320, 3), dtype=np.uint8)
        cv2.circle(image, (160, 4), 4, (255, 255, 255), thickness=-1)
        cv2.circle(image, (120, 130), 9, (255, 255, 255), thickness=-1)

        cfg = {
            "method": "clahe_multi",
            "clahe": True,
            "base_threshold": 235,
            "sensitive_threshold": 205,
            "crop_margin_ratio": 0.05,
            "min_area": 10,
            "max_area": 2000,
            "morph_kernel": 3,
            "morph_iterations": 1,
        }

        detections = detect_bright_spots(image, cfg)
        points = [np.asarray(item.point, dtype=np.float64) for item in detections if item.success and item.point is not None]
        self.assertGreaterEqual(len(points), 1)
        self.assertLess(_nearest_distance(np.array([120.0, 130.0]), points), 16.0)
        self.assertGreater(_nearest_distance(np.array([160.0, 4.0]), points), 30.0)


if __name__ == "__main__":
    unittest.main()
