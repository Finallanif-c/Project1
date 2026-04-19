from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.config_io import load_yaml
from anti_glare.detection.bright_spot import detect_bright_spot, draw_detection
from anti_glare.types import DetectionResult, FramePacket, StereoDetectionMatch, TriangulationResult
from anti_glare.utils.ui import wait_for_quit_key


class StereoTriangulator:
    def __init__(self, stereo_yaml_path: str | Path) -> None:
        data = load_yaml(stereo_yaml_path)
        self.K1 = np.asarray(data["left"]["K"], dtype=np.float64)
        self.D1 = np.asarray(data["left"]["D"], dtype=np.float64).reshape(-1, 1)
        self.K2 = np.asarray(data["right"]["K"], dtype=np.float64)
        self.D2 = np.asarray(data["right"]["D"], dtype=np.float64).reshape(-1, 1)
        self.R = np.asarray(data["R"], dtype=np.float64)
        self.T = np.asarray(data["T"], dtype=np.float64).reshape(3, 1)
        rectification = data.get("rectification", {})
        self.R1 = np.asarray(rectification["R1"], dtype=np.float64) if "R1" in rectification else None
        self.R2 = np.asarray(rectification["R2"], dtype=np.float64) if "R2" in rectification else None
        self.P1 = np.asarray(rectification["P1"], dtype=np.float64) if "P1" in rectification else None
        self.P2 = np.asarray(rectification["P2"], dtype=np.float64) if "P2" in rectification else None

    def triangulate(self, left_detection: DetectionResult, right_detection: DetectionResult) -> TriangulationResult:
        if not left_detection.success or not right_detection.success:
            return TriangulationResult(False, None, 0.0, left_detection, right_detection, "missing_detection")
        assert left_detection.point is not None and right_detection.point is not None
        left_point = np.asarray(left_detection.point, dtype=np.float64).reshape(1, 1, 2)
        right_point = np.asarray(right_detection.point, dtype=np.float64).reshape(1, 1, 2)
        left_norm = cv2.undistortPoints(left_point, self.K1, self.D1).reshape(2, 1)
        right_norm = cv2.undistortPoints(right_point, self.K2, self.D2).reshape(2, 1)
        P1 = np.hstack([np.eye(3), np.zeros((3, 1), dtype=np.float64)])
        P2 = np.hstack([self.R, self.T])
        point_h = cv2.triangulatePoints(P1, P2, left_norm, right_norm).reshape(4)
        if abs(point_h[3]) < 1e-9:
            return TriangulationResult(False, None, 0.0, left_detection, right_detection, "point_at_infinity")
        point_3d = point_h[:3] / point_h[3]
        z_left = float(point_3d[2])
        z_right = float((self.R @ point_3d.reshape(3, 1) + self.T)[2, 0])
        if z_left <= 0 or z_right <= 0:
            return TriangulationResult(False, None, 0.0, left_detection, right_detection, "negative_depth")
        disparity = float(abs(left_detection.point[0] - right_detection.point[0]))
        confidence = float(min(left_detection.confidence, right_detection.confidence) * min(1.0, disparity / 10.0))
        return TriangulationResult(True, point_3d, confidence, left_detection, right_detection)

    def rectify_detections(self, detections: list[DetectionResult], side: str) -> np.ndarray:
        valid_points = [
            np.asarray(detection.point, dtype=np.float64)
            for detection in detections
            if detection.success and detection.point is not None
        ]
        if not valid_points:
            return np.empty((0, 2), dtype=np.float64)
        points = np.asarray(valid_points, dtype=np.float64).reshape(-1, 1, 2)
        if side == "left":
            if self.R1 is not None and self.P1 is not None:
                rectified = cv2.undistortPoints(points, self.K1, self.D1, R=self.R1, P=self.P1)
            else:
                rectified = cv2.undistortPoints(points, self.K1, self.D1)
        else:
            if self.R2 is not None and self.P2 is not None:
                rectified = cv2.undistortPoints(points, self.K2, self.D2, R=self.R2, P=self.P2)
            else:
                rectified = cv2.undistortPoints(points, self.K2, self.D2)
        return rectified.reshape(-1, 2)

    def match_and_triangulate(
        self,
        left_detections: list[DetectionResult],
        right_detections: list[DetectionResult],
        match_cfg: dict[str, Any] | None = None,
    ) -> list[StereoDetectionMatch]:
        match_cfg = match_cfg or {}
        valid_left = [detection for detection in left_detections if detection.success and detection.point is not None]
        valid_right = [detection for detection in right_detections if detection.success and detection.point is not None]
        if not valid_left or not valid_right:
            return []

        left_rect = self.rectify_detections(valid_left, "left")
        right_rect = self.rectify_detections(valid_right, "right")
        if left_rect.size == 0 or right_rect.size == 0:
            return []

        max_epipolar = float(match_cfg.get("max_epipolar_error_px", 4.0))
        min_disparity = float(match_cfg.get("min_disparity_px", 1.0))
        max_disparity = float(match_cfg.get("max_disparity_px", 2000.0))
        epipolar_weight = float(match_cfg.get("epipolar_weight", 1.0))
        order_weight = float(match_cfg.get("order_weight", 0.8))
        area_weight = float(match_cfg.get("area_weight", 0.25))
        confidence_weight = float(match_cfg.get("confidence_weight", 0.5))
        max_matches = max(1, int(match_cfg.get("max_matches", min(len(valid_left), len(valid_right)))))

        left_order = np.argsort(left_rect[:, 0])
        right_order = np.argsort(right_rect[:, 0])
        left_rank = {int(idx): rank for rank, idx in enumerate(left_order)}
        right_rank = {int(idx): rank for rank, idx in enumerate(right_order)}

        candidates: list[StereoDetectionMatch] = []
        for left_idx, left_detection in enumerate(valid_left):
            left_area = float(left_detection.debug.get("area", 1.0))
            for right_idx, right_detection in enumerate(valid_right):
                dy = float(abs(left_rect[left_idx, 1] - right_rect[right_idx, 1]))
                if dy > max_epipolar:
                    continue
                disparity = float(abs(left_rect[left_idx, 0] - right_rect[right_idx, 0]))
                if disparity < min_disparity or disparity > max_disparity:
                    continue

                triangulation = self.triangulate(left_detection, right_detection)
                if not triangulation.success:
                    continue

                right_area = float(right_detection.debug.get("area", 1.0))
                area_gap = float(abs(np.log(max(left_area, 1.0) / max(right_area, 1.0))))
                rank_gap = float(abs(left_rank[left_idx] - right_rank[right_idx]))
                confidence_gap = float(2.0 - left_detection.confidence - right_detection.confidence)
                cost = (
                    epipolar_weight * dy
                    + order_weight * rank_gap
                    + area_weight * area_gap
                    + confidence_weight * confidence_gap
                )
                candidates.append(
                    StereoDetectionMatch(
                        left_detection=left_detection,
                        right_detection=right_detection,
                        triangulation=triangulation,
                        rectified_delta_y_px=dy,
                        disparity_px=disparity,
                        match_cost=cost,
                    )
                )

        if not candidates:
            return []

        candidates.sort(key=lambda item: item.match_cost)
        selected: list[StereoDetectionMatch] = []
        used_left: set[int] = set()
        used_right: set[int] = set()
        for candidate in candidates:
            left_key = id(candidate.left_detection)
            right_key = id(candidate.right_detection)
            if left_key in used_left or right_key in used_right:
                continue
            selected.append(candidate)
            used_left.add(left_key)
            used_right.add(right_key)
            if len(selected) >= max_matches:
                break

        selected.sort(key=lambda item: float(item.left_detection.point[0]) if item.left_detection.point is not None else 0.0)
        return selected


def reconstruct_sequence(left_source: Any, right_source: Any, detector_cfg: dict[str, Any],
                         stereo_yaml_path: str | Path, output_npz: str | Path,
                         preview: bool = False) -> dict[str, Any]:
    triangulator = StereoTriangulator(stereo_yaml_path)
    timestamps: list[float] = []
    left_points: list[np.ndarray] = []
    right_points: list[np.ndarray] = []
    points_3d: list[np.ndarray] = []
    confidence: list[float] = []
    success: list[bool] = []

    window_name = "triangulation_preview"
    if preview:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            left_packet: FramePacket | None = left_source.read()
            right_packet: FramePacket | None = right_source.read()
            if left_packet is None or right_packet is None:
                break
            left_detection = detect_bright_spot(left_packet.image, detector_cfg)
            right_detection = detect_bright_spot(right_packet.image, detector_cfg)
            tri = triangulator.triangulate(left_detection, right_detection)
            timestamps.append(float(0.5 * (left_packet.timestamp + right_packet.timestamp)))
            left_points.append(np.asarray(left_detection.point if left_detection.point is not None else [-1.0, -1.0]))
            right_points.append(np.asarray(right_detection.point if right_detection.point is not None else [-1.0, -1.0]))
            points_3d.append(np.asarray(tri.point_3d if tri.point_3d is not None else [np.nan, np.nan, np.nan]))
            confidence.append(float(tri.confidence))
            success.append(bool(tri.success))

            if preview:
                left_view = draw_detection(left_packet.image, left_detection, "left")
                right_view = draw_detection(right_packet.image, right_detection, "right")
                view = np.hstack([cv2.resize(left_view, (960, 540)), cv2.resize(right_view, (960, 540))])
                message = "3D valid" if tri.success else f"triangulation failed: {tri.reason}"
                cv2.putText(view, message, (20, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imshow(window_name, view)
                if wait_for_quit_key():
                    break
    finally:
        if preview:
            cv2.destroyWindow(window_name)

    output_path = Path(output_npz)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        left_points=np.asarray(left_points, dtype=np.float64),
        right_points=np.asarray(right_points, dtype=np.float64),
        points_3d=np.asarray(points_3d, dtype=np.float64),
        confidence=np.asarray(confidence, dtype=np.float64),
        success=np.asarray(success, dtype=bool),
    )
    return {
        "output_npz": str(output_path),
        "num_frames": len(timestamps),
        "num_valid_points": int(np.sum(np.asarray(success, dtype=np.int32))),
    }
