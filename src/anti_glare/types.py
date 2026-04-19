from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(slots=True)
class Transform:
    R: np.ndarray
    t: np.ndarray

    @classmethod
    def identity(cls) -> "Transform":
        return cls(np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))

    def as_matrix(self) -> np.ndarray:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.R
        matrix[:3, 3] = self.t
        return matrix

    def apply(self, points: np.ndarray) -> np.ndarray:
        points_2d = np.atleast_2d(points).astype(np.float64)
        transformed = (self.R @ points_2d.T).T + self.t.reshape(1, 3)
        if np.asarray(points).ndim == 1:
            return transformed[0]
        return transformed

    def inverse(self) -> "Transform":
        R_inv = self.R.T
        t_inv = -R_inv @ self.t
        return Transform(R_inv, t_inv)

    def to_yaml_dict(self) -> dict[str, Any]:
        return {"R": self.R.tolist(), "t": self.t.tolist()}


@dataclass(slots=True)
class FramePacket:
    role: str
    image: np.ndarray
    timestamp: float
    frame_index: int = 0


@dataclass(slots=True)
class DetectionResult:
    success: bool
    point: np.ndarray | None
    confidence: float
    method: str
    debug: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None


@dataclass(slots=True)
class TriangulationResult:
    success: bool
    point_3d: np.ndarray | None
    confidence: float
    left_detection: DetectionResult
    right_detection: DetectionResult
    reason: str | None = None


@dataclass(slots=True)
class StereoDetectionMatch:
    left_detection: DetectionResult
    right_detection: DetectionResult
    triangulation: TriangulationResult
    rectified_delta_y_px: float
    disparity_px: float
    match_cost: float


@dataclass(slots=True)
class ScreenHit:
    valid: bool
    reason: str | None
    world_point: np.ndarray | None
    alpha: float | None
    beta: float | None
    pixel: tuple[float, float] | None


@dataclass(slots=True)
class LineFit:
    origin: np.ndarray
    direction: np.ndarray
    rms_distance: float
    max_distance: float


@dataclass(slots=True)
class LineCorrespondence:
    label: str
    face_points: np.ndarray
    world_points: np.ndarray
    face_line: LineFit
    world_line: LineFit
