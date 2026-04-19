from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(slots=True)
class PatternSpec:
    squares_x: int
    squares_y: int
    inner_corners_x: int
    inner_corners_y: int
    square_size_m: float
    detector: str = "findChessboardCornersSB"

    @property
    def pattern_size(self) -> tuple[int, int]:
        return (self.inner_corners_x, self.inner_corners_y)


def normalize_pattern_config(pattern_cfg: dict[str, Any]) -> PatternSpec:
    squares_x = int(pattern_cfg.get("squares_x", 0) or 0)
    squares_y = int(pattern_cfg.get("squares_y", 0) or 0)
    inner_x = int(pattern_cfg.get("inner_corners_x", 0) or 0)
    inner_y = int(pattern_cfg.get("inner_corners_y", 0) or 0)
    if inner_x <= 0 and squares_x > 1:
        inner_x = squares_x - 1
    if inner_y <= 0 and squares_y > 1:
        inner_y = squares_y - 1
    if squares_x <= 0 and inner_x > 0:
        squares_x = inner_x + 1
    if squares_y <= 0 and inner_y > 0:
        squares_y = inner_y + 1
    if inner_x <= 0 or inner_y <= 0:
        raise ValueError("Chessboard config must define inner_corners_x / inner_corners_y or squares_x / squares_y.")
    if squares_x > 0 and squares_x != inner_x + 1:
        raise ValueError("squares_x must equal inner_corners_x + 1 for chessboard patterns.")
    if squares_y > 0 and squares_y != inner_y + 1:
        raise ValueError("squares_y must equal inner_corners_y + 1 for chessboard patterns.")
    return PatternSpec(
        squares_x=squares_x,
        squares_y=squares_y,
        inner_corners_x=inner_x,
        inner_corners_y=inner_y,
        square_size_m=float(pattern_cfg.get("square_size_m", 0.025)),
        detector=str(pattern_cfg.get("detector", "findChessboardCornersSB")),
    )


def build_object_points(pattern: PatternSpec) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(pattern.inner_corners_x), np.arange(pattern.inner_corners_y))
    points = np.zeros((pattern.inner_corners_x * pattern.inner_corners_y, 3), dtype=np.float32)
    points[:, 0] = xs.reshape(-1) * pattern.square_size_m
    points[:, 1] = ys.reshape(-1) * pattern.square_size_m
    return points


def detect_chessboard(image: np.ndarray, pattern: PatternSpec) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    detector = pattern.detector.lower()
    found = False
    corners: np.ndarray | None = None
    if detector == "findchessboardcornerssb":
        found, corners = cv2.findChessboardCornersSB(gray, pattern.pattern_size, flags=flags)
        if found and corners is not None:
            corners = corners.astype(np.float32)
    elif detector == "findchessboardcorners":
        found, corners = cv2.findChessboardCorners(gray, pattern.pattern_size)
    else:
        raise ValueError(f"Unsupported chessboard detector: {pattern.detector}")
    if found and corners is not None:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
        refined = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), criteria)
        return True, refined, {"detector": pattern.detector}
    return False, None, analyze_failure(gray)


def analyze_failure(gray: np.ndarray) -> dict[str, Any]:
    mean_intensity = float(np.mean(gray))
    std_intensity = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    reasons: list[str] = []
    if std_intensity < 18:
        reasons.append("low_contrast_or_ir_pattern_issue")
    if blur_score < 30:
        reasons.append("motion_blur_or_out_of_focus")
    if mean_intensity < 40:
        reasons.append("image_too_dark")
    if mean_intensity > 220:
        reasons.append("image_too_bright")
    if not reasons:
        reasons.append("pattern_not_found_or_corner_count_mismatch")
    return {
        "mean_intensity": mean_intensity,
        "std_intensity": std_intensity,
        "blur_score": blur_score,
        "reasons": reasons,
    }


def draw_corners(image: np.ndarray, pattern: PatternSpec, corners: np.ndarray, found: bool = True) -> np.ndarray:
    canvas = image.copy()
    cv2.drawChessboardCorners(canvas, pattern.pattern_size, corners, found)
    return canvas
