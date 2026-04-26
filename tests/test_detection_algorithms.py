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

from anti_glare.detection.bright_spot import detect_bright_spot, detect_bright_spots, detect_bright_spots_debug
from anti_glare.detection.eye_center import detect_eye_center, eye_points_array_from_detection


def _nearest_distance(point: np.ndarray, detections: list[np.ndarray]) -> float:
    if not detections:
        return float("inf")
    return float(min(np.linalg.norm(point - item) for item in detections))


class DetectionAlgorithmTests(unittest.TestCase):
    @staticmethod
    def _light_cfg(state_key: str, **overrides: float | int | str | bool | None) -> dict[str, object]:
        cfg: dict[str, object] = {
            "method": "global_threshold",
            "state_key": state_key,
            "blur_ksize": 3,
            "downscale": 0.25,
            "threshold_update_interval": 10,
            "threshold_k": 1.3,
            "threshold_min": 120.0,
            "threshold_max": 254.0,
            "expand_k": 0.6,
            "expand_min": 90.0,
            "expand_max": 245.0,
            "use_local_contrast": False,
            "local_background_ksize": 31,
            "min_local_contrast": 6.0,
            "min_expand_local_contrast": 1.0,
            "seed_close_kernel": 3,
            "expand_padding": 6,
            "expand_connect_kernel": 3,
            "min_area": 30,
            "max_area": 5000,
            "max_candidates": 8,
            "confidence_scale": 48,
        }
        cfg.update(overrides)
        return cfg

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

    def test_yunet_eyes_returns_midpoint_and_both_eye_points(self) -> None:
        image = np.full((220, 320, 3), 180, dtype=np.uint8)
        faces = np.asarray(
            [
                [
                    70.0,
                    45.0,
                    180.0,
                    130.0,
                    200.0,
                    110.0,
                    120.0,
                    108.0,
                    160.0,
                    138.0,
                    210.0,
                    155.0,
                    110.0,
                    154.0,
                    0.91,
                ]
            ],
            dtype=np.float64,
        )

        cfg = {
            "kind": "eye",
            "method": "yunet_eyes",
            "clahe": False,
            "blur_ksize": 3,
        }

        with patch("anti_glare.detection.eye_center._detect_yunet_faces", return_value=(faces, None)):
            detection = detect_eye_center(image, cfg)

        self.assertTrue(detection.success)
        self.assertIsNotNone(detection.point)
        assert detection.point is not None
        self.assertLess(np.linalg.norm(detection.point - np.array([160.0, 109.0])), 1.0)
        self.assertEqual(detection.method, "yunet_eyes")
        self.assertEqual(detection.debug.get("selected_source"), "yunet_eyes")
        self.assertEqual(detection.debug.get("left_eye_point"), [120.0, 108.0])
        self.assertEqual(detection.debug.get("right_eye_point"), [200.0, 110.0])
        eye_points = eye_points_array_from_detection(detection)
        self.assertEqual(eye_points.shape, (2, 2))
        self.assertTrue(np.allclose(eye_points[0], [120.0, 108.0]))
        self.assertTrue(np.allclose(eye_points[1], [200.0, 110.0]))

    def test_multi_light_detection_returns_multiple_points(self) -> None:
        image = np.zeros((240, 360, 3), dtype=np.uint8)
        expected = [np.array([60.0, 90.0]), np.array([160.0, 100.0]), np.array([260.0, 110.0])]
        for center in expected:
            cv2.circle(image, tuple(center.astype(int)), 18, (255, 255, 255), thickness=-1)
        image = cv2.GaussianBlur(image, (11, 11), 1.4)

        cfg = self._light_cfg("multi_points", min_area=40, max_area=3000)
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

        cfg = self._light_cfg("merged_peaks", downscale=0.5, min_area=40, max_area=6000)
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

    def test_global_threshold_detects_spots_in_bright_ambient_scene(self) -> None:
        h, w = 240, 360
        x = np.linspace(0, 1, w, dtype=np.float64).reshape(1, -1)
        y = np.linspace(0, 1, h, dtype=np.float64).reshape(-1, 1)
        ambient = 206.0 + 28.0 * x + 20.0 * y
        image = np.repeat(ambient[:, :, None], 3, axis=2).astype(np.uint8)

        targets = [np.array([95.0, 120.0]), np.array([185.0, 135.0])]
        for target in targets:
            cv2.circle(image, tuple(target.astype(int)), 14, (255, 255, 255), thickness=-1)
        image = cv2.GaussianBlur(image, (7, 7), 1.1)

        cfg = self._light_cfg(
            "bright_ambient",
            blur_ksize=0,
            crop_margin_ratio=0.0,
            downscale=0.5,
            threshold_k=1.1,
            expand_k=0.3,
            min_area=20,
            max_area=2600,
        )
        detections = detect_bright_spots(image, cfg)
        points = [np.asarray(item.point, dtype=np.float64) for item in detections if item.success and item.point is not None]
        self.assertGreaterEqual(len(points), 2)
        for target in targets:
            self.assertLess(_nearest_distance(target, points), 14.0)

    def test_local_contrast_detects_small_glare_on_bright_background(self) -> None:
        image = np.full((220, 320, 3), 228, dtype=np.uint8)
        cv2.circle(image, (145, 108), 7, (255, 255, 255), thickness=-1)
        image = cv2.GaussianBlur(image, (5, 5), 0.8)

        cfg = self._light_cfg(
            "small_glare_bright_room",
            crop_margin_ratio=0.0,
            downscale=0.5,
            threshold_min=210.0,
            threshold_k=1.0,
            expand_k=0.3,
            use_local_contrast=True,
            min_local_contrast=5.0,
            min_area=8,
            max_area=700,
        )
        detection = detect_bright_spot(image, cfg)

        self.assertTrue(detection.success)
        self.assertIsNotNone(detection.point)
        assert detection.point is not None
        self.assertLess(np.linalg.norm(detection.point - np.array([145.0, 108.0])), 10.0)
        self.assertGreater(float(detection.debug.get("peak_local_contrast", 0.0)), 0.0)

    def test_local_contrast_avoids_false_positive_on_uniform_bright_background(self) -> None:
        image = np.full((180, 260, 3), 232, dtype=np.uint8)
        cfg = self._light_cfg("uniform_bright", blur_ksize=0, min_area=10, max_area=2000)
        detections = detect_bright_spots(image, cfg)
        self.assertFalse(any(item.success for item in detections))

    def test_watermark_crop_ignores_top_edge_glare(self) -> None:
        image = np.zeros((220, 320, 3), dtype=np.uint8)
        cv2.circle(image, (160, 4), 4, (255, 255, 255), thickness=-1)
        cv2.circle(image, (120, 130), 18, (255, 255, 255), thickness=-1)

        cfg = self._light_cfg("watermark_crop", crop_margin_ratio=0.05, min_area=20, max_area=2200)

        detections = detect_bright_spots(image, cfg)
        points = [np.asarray(item.point, dtype=np.float64) for item in detections if item.success and item.point is not None]
        self.assertGreaterEqual(len(points), 1)
        self.assertLess(_nearest_distance(np.array([120.0, 130.0]), points), 16.0)
        self.assertGreater(_nearest_distance(np.array([160.0, 4.0]), points), 30.0)

    def test_threshold_is_reused_between_refresh_intervals(self) -> None:
        base = np.zeros((180, 240, 3), dtype=np.uint8)
        cv2.circle(base, (80, 90), 18, (255, 255, 255), thickness=-1)
        darker = np.full((180, 240, 3), 40, dtype=np.uint8)
        cv2.circle(darker, (160, 90), 18, (255, 255, 255), thickness=-1)

        cfg = self._light_cfg(
            "threshold_cache",
            threshold_update_interval=10,
            threshold_k=1.2,
            expand_k=0.4,
            blur_ksize=0,
            min_area=30,
            max_area=3000,
        )

        _, first_debug = detect_bright_spots_debug(base, cfg)
        first_threshold = float(first_debug["meta"]["threshold"])
        for _ in range(8):
            detect_bright_spots(darker, cfg)
        _, tenth_debug = detect_bright_spots_debug(darker, cfg)
        tenth_threshold = float(tenth_debug["meta"]["threshold"])

        self.assertAlmostEqual(first_threshold, tenth_threshold, delta=1e-6)

    def test_threshold_uses_sqrt_std_after_median_blur(self) -> None:
        gray = np.asarray(
            [
                [10, 10, 10, 10, 10, 10, 10],
                [10, 40, 40, 40, 40, 40, 10],
                [10, 40, 255, 80, 80, 40, 10],
                [10, 40, 80, 120, 80, 40, 10],
                [10, 40, 80, 80, 80, 40, 10],
                [10, 40, 40, 40, 40, 40, 10],
                [10, 10, 10, 10, 10, 10, 10],
            ],
            dtype=np.uint8,
        )
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cfg = self._light_cfg(
            "sqrt_std_formula",
            crop_margin_ratio=0.0,
            downscale=1.0,
            blur_ksize=0,
            median_blur_ksize=3,
            threshold_k=2.0,
            expand_k=1.0,
            threshold_min=0.0,
            threshold_max=255.0,
            expand_min=0.0,
            expand_max=255.0,
        )

        _, debug_payload = detect_bright_spots_debug(image, cfg)
        filtered = cv2.medianBlur(gray, 3)
        expected_threshold = float(np.mean(filtered) + 2.0 * np.sqrt(np.std(filtered)))
        expected_expand_threshold = float(np.mean(filtered) + 1.0 * np.sqrt(np.std(filtered)))

        self.assertAlmostEqual(float(debug_payload["meta"]["threshold"]), expected_threshold, delta=1e-6)
        self.assertAlmostEqual(float(debug_payload["meta"]["expand_threshold"]), expected_expand_threshold, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
