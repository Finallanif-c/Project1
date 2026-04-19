from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from anti_glare.calibration.chessboard import PatternSpec
from anti_glare.utils.geometry import rms


def mono_reprojection_errors(
    object_points: list[np.ndarray],
    image_points: list[np.ndarray],
    rvecs: list[np.ndarray],
    tvecs: list[np.ndarray],
    K: np.ndarray,
    D: np.ndarray,
) -> list[float]:
    errors: list[float] = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        diff = projected.reshape(-1, 2) - img.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(diff**2, axis=1)))))
    return errors


def build_mono_report(
    camera_name: str,
    pattern: PatternSpec,
    image_count: int,
    valid_count: int,
    rms_px: float,
    per_image_errors: list[float],
    failure_stats: dict[str, int],
) -> dict[str, Any]:
    suggestions: list[str] = []
    if rms_px > 0.5:
        suggestions.append("单目标定 RMS 建议尽量 < 0.5 px，可增加姿态与距离覆盖。")
    if valid_count < 20:
        suggestions.append("建议每个相机尽量保留 20~40 张有效图像。")
    if failure_stats.get("low_contrast_or_ir_pattern_issue", 0) > 0:
        suggestions.append("IR 相机下普通打印棋盘对比度可能不足，建议单独调整曝光/增益并使用 IR 友好图案。")
    if failure_stats.get("pattern_not_found_or_corner_count_mismatch", 0) > 0:
        suggestions.append("请检查 squares_x/squares_y 与 inner_corners_x/inner_corners_y 是否配置正确。")
    return {
        "camera_name": camera_name,
        "pattern": {
            "squares_x": pattern.squares_x,
            "squares_y": pattern.squares_y,
            "inner_corners_x": pattern.inner_corners_x,
            "inner_corners_y": pattern.inner_corners_y,
            "square_size_m": pattern.square_size_m,
            "detector": pattern.detector,
        },
        "image_count": image_count,
        "valid_count": valid_count,
        "detection_success_rate": float(valid_count / image_count) if image_count else 0.0,
        "mono_rms_px": rms_px,
        "mean_reprojection_error_px": float(np.mean(per_image_errors)) if per_image_errors else 0.0,
        "max_reprojection_error_px": float(np.max(per_image_errors)) if per_image_errors else 0.0,
        "failure_stats": failure_stats,
        "suggestions": suggestions,
    }


def build_stereo_report(
    pair_name: str,
    valid_pairs: int,
    total_pairs: int,
    stereo_rms_px: float,
    epipolar_errors_px: list[float],
    baseline_m: float,
    sync_stats: dict[str, float | int],
) -> dict[str, Any]:
    suggestions: list[str] = []
    if stereo_rms_px > 0.8:
        suggestions.append("双目标定 RMS 偏高，建议检查同步并增加棋盘格角度变化。")
    if epipolar_errors_px and float(np.mean(epipolar_errors_px)) > 1.0:
        suggestions.append("校正后极线误差建议尽量 < 1 px。")
    if valid_pairs < 15:
        suggestions.append("建议至少保留 15~30 组有效双目样本。")
    return {
        "pair_name": pair_name,
        "valid_pairs": valid_pairs,
        "total_pairs": total_pairs,
        "detection_success_rate": float(valid_pairs / total_pairs) if total_pairs else 0.0,
        "stereo_rms_px": stereo_rms_px,
        "epipolar_error_mean_px": float(np.mean(epipolar_errors_px)) if epipolar_errors_px else 0.0,
        "epipolar_error_rms_px": rms(np.asarray(epipolar_errors_px, dtype=np.float64)) if epipolar_errors_px else 0.0,
        "epipolar_error_max_px": float(np.max(epipolar_errors_px)) if epipolar_errors_px else 0.0,
        "baseline_length_m": baseline_m,
        "sync_stats": sync_stats,
        "suggestions": suggestions,
    }
