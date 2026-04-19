from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.config_io import load_yaml
from anti_glare.detection.dark_line import Line2DCandidate
from anti_glare.utils.geometry import normalize


def _segment_rays(segment: Line2DCandidate, K: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray([segment.p0, segment.p1], dtype=np.float64).reshape(-1, 1, 2)
    undistorted = cv2.undistortPoints(points, K, D).reshape(-1, 2)
    rays = np.column_stack([undistorted, np.ones(2, dtype=np.float64)])
    return normalize(rays[0]), normalize(rays[1])


def _plane_from_segment(segment: Line2DCandidate, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    ray0, ray1 = _segment_rays(segment, K, D)
    return normalize(np.cross(ray0, ray1))


def _project_to_left_image(point_3d: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    projected, _ = cv2.projectPoints(
        np.asarray(point_3d, dtype=np.float64).reshape(1, 3),
        np.zeros((3, 1), dtype=np.float64),
        np.zeros((3, 1), dtype=np.float64),
        K,
        D,
    )
    return projected.reshape(2)


def reconstruct_stereo_line(
    stereo_yaml_path: str | Path,
    left_segment: Line2DCandidate,
    right_segment: Line2DCandidate,
    sample_extent_m: float = 0.5,
) -> dict[str, Any]:
    stereo = load_yaml(stereo_yaml_path)
    K1 = np.asarray(stereo["left"]["K"], dtype=np.float64)
    D1 = np.asarray(stereo["left"]["D"], dtype=np.float64).reshape(-1, 1)
    K2 = np.asarray(stereo["right"]["K"], dtype=np.float64)
    D2 = np.asarray(stereo["right"]["D"], dtype=np.float64).reshape(-1, 1)
    R = np.asarray(stereo["R"], dtype=np.float64)
    T = np.asarray(stereo["T"], dtype=np.float64).reshape(3)

    plane_left = _plane_from_segment(left_segment, K1, D1)
    plane_right_in_right = _plane_from_segment(right_segment, K2, D2)
    plane_right = normalize(R.T @ plane_right_in_right)
    right_center_in_left = -R.T @ T

    direction = np.cross(plane_left, plane_right)
    if np.linalg.norm(direction) <= 1e-9:
        raise RuntimeError("Selected stereo line candidates are nearly parallel in 3D and cannot define a line.")
    direction = normalize(direction)

    d_left = 0.0
    d_right = -float(np.dot(plane_right, right_center_in_left))
    A = np.vstack([plane_left, plane_right, direction])
    b = np.asarray([-d_left, -d_right, 0.0], dtype=np.float64)
    origin = np.linalg.solve(A, b)

    projected_delta = _project_to_left_image(origin + 0.1 * direction, K1, D1) - _project_to_left_image(origin, K1, D1)
    if float(np.dot(projected_delta, left_segment.direction)) < 0.0:
        direction = -direction

    points = np.asarray(
        [
            origin - sample_extent_m * direction,
            origin,
            origin + sample_extent_m * direction,
        ],
        dtype=np.float64,
    )
    return {
        "origin": origin.astype(float).tolist(),
        "direction": direction.astype(float).tolist(),
        "points": points.astype(float).tolist(),
        "sample_extent_m": float(sample_extent_m),
    }
