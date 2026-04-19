from __future__ import annotations

import math

import cv2
import numpy as np

from anti_glare.types import LineFit


def normalize(vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(array)
    if norm < eps:
        raise ValueError("Cannot normalize a near-zero vector.")
    return array / norm


def fit_line_3d(points: np.ndarray) -> LineFit:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("fit_line_3d expects at least two 3D points.")
    origin = points.mean(axis=0)
    centered = points - origin
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = normalize(vt[0])
    projected = centered @ direction
    residuals = centered - np.outer(projected, direction)
    distances = np.linalg.norm(residuals, axis=1)
    return LineFit(
        origin=origin,
        direction=direction,
        rms_distance=float(np.sqrt(np.mean(distances**2))),
        max_distance=float(np.max(distances)),
    )

def point_line_distance(points: np.ndarray, line_origin: np.ndarray, line_direction: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    origin = np.asarray(line_origin, dtype=np.float64)
    direction = normalize(line_direction)
    offsets = points - origin.reshape(1, 3)
    projected = offsets @ direction
    residuals = offsets - np.outer(projected, direction)
    return np.linalg.norm(residuals, axis=1)


def matrix_to_rotvec(matrix: np.ndarray) -> np.ndarray:
    rotvec, _ = cv2.Rodrigues(np.asarray(matrix, dtype=np.float64))
    return rotvec.reshape(3)


def rotvec_to_matrix(rotvec: np.ndarray) -> np.ndarray:
    matrix, _ = cv2.Rodrigues(np.asarray(rotvec, dtype=np.float64).reshape(3, 1))
    return matrix


def rms(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return 0.0
    return float(math.sqrt(np.mean(array**2)))
