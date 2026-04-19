from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

from anti_glare.calibration.chessboard import build_object_points, detect_chessboard, draw_corners, normalize_pattern_config
from anti_glare.calibration.reports import build_mono_report, mono_reprojection_errors
from anti_glare.config_io import save_yaml

LOGGER = logging.getLogger(__name__)


def list_image_files(image_dir: str | Path) -> list[Path]:
    root = Path(image_dir)
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in extensions)


def calibrate_mono_camera(camera_name: str, image_dir: str | Path, pattern_cfg: dict[str, Any],
                          output_path: str | Path, report_path: str | Path | None = None,
                          failures_dir: str | Path | None = None) -> dict[str, Any]:
    pattern = normalize_pattern_config(pattern_cfg)
    image_paths = list_image_files(image_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {image_dir}")

    object_points_template = build_object_points(pattern)
    object_points = []
    image_points = []
    failure_counter: Counter[str] = Counter()
    image_size: tuple[int, int] | None = None

    if failures_dir:
        Path(failures_dir).mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            LOGGER.warning("Skipping unreadable image: %s", image_path)
            continue
        if image_size is None:
            image_size = (image.shape[1], image.shape[0])
        found, corners, diagnostics = detect_chessboard(image, pattern)
        if found and corners is not None:
            object_points.append(object_points_template.copy())
            image_points.append(corners)
        else:
            for reason in diagnostics.get("reasons", ["unknown_failure"]):
                failure_counter[reason] += 1
            if failures_dir:
                preview = image.copy()
                y = 30
                for reason in diagnostics.get("reasons", []):
                    cv2.putText(preview, reason, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    y += 30
                cv2.imwrite(str(Path(failures_dir) / f"{image_path.stem}_failure.png"), preview)

    if len(image_points) < 5 or image_size is None:
        raise RuntimeError("Not enough valid chessboard detections for mono calibration.")

    rms_px, K, D, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, image_size, None, None)
    per_image_errors = mono_reprojection_errors(object_points, image_points, rvecs, tvecs, K, D)
    result = {
        "camera_name": camera_name,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "K": K.tolist(),
        "D": D.reshape(-1).tolist(),
        "rms": float(rms_px),
        "valid_frames": len(image_points),
        "pattern": {
            "squares_x": pattern.squares_x,
            "squares_y": pattern.squares_y,
            "inner_corners_x": pattern.inner_corners_x,
            "inner_corners_y": pattern.inner_corners_y,
            "square_size_m": pattern.square_size_m,
            "detector": pattern.detector,
        },
        "per_image_reprojection_error_px": per_image_errors,
        "failure_stats": dict(failure_counter),
    }
    save_yaml(output_path, result)
    if report_path:
        save_yaml(
            report_path,
            build_mono_report(
                camera_name=camera_name,
                pattern=pattern,
                image_count=len(image_paths),
                valid_count=len(image_points),
                rms_px=float(rms_px),
                per_image_errors=per_image_errors,
                failure_stats=dict(failure_counter),
            ),
        )
    return result


def generate_corner_preview(image_path: str | Path, pattern_cfg: dict[str, Any], output_path: str | Path) -> bool:
    pattern = normalize_pattern_config(pattern_cfg)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    found, corners, _ = detect_chessboard(image, pattern)
    if not found or corners is None:
        return False
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), draw_corners(image, pattern, corners))
    return True
