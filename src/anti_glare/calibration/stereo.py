from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.calibration.chessboard import build_object_points, detect_chessboard, normalize_pattern_config
from anti_glare.calibration.reports import build_stereo_report
from anti_glare.config_io import load_yaml, save_yaml
from anti_glare.utils.time_sync import match_timestamps


def load_intrinsic(path: str | Path) -> dict[str, Any]:
    return load_yaml(path)


def list_image_files(image_dir: str | Path) -> list[Path]:
    root = Path(image_dir)
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in extensions)


def _load_timestamps(timestamp_path: str | Path | None, count: int) -> np.ndarray | None:
    if not timestamp_path:
        return None
    loaded = np.load(str(timestamp_path))
    if isinstance(loaded, np.lib.npyio.NpzFile):
        values = loaded[loaded.files[0]]
    else:
        values = loaded
    values = np.asarray(values, dtype=np.float64)
    if len(values) < count:
        raise ValueError(f"Timestamp file {timestamp_path} has fewer entries than images.")
    return values[:count]


def pair_image_paths(left_dir: str | Path, right_dir: str | Path,
                     left_timestamps: str | Path | None = None,
                     right_timestamps: str | Path | None = None,
                     max_delta_s: float = 0.04) -> tuple[list[tuple[Path, Path]], dict[str, float | int]]:
    left_paths = list_image_files(left_dir)
    right_paths = list_image_files(right_dir)
    if not left_paths or not right_paths:
        raise FileNotFoundError("Stereo calibration requires images on both sides.")

    stats: dict[str, float | int] = {
        "matched_pairs": 0,
        "skipped_pairs": 0,
        "mean_delta_s": 0.0,
        "max_delta_s": 0.0,
    }
    left_ts = _load_timestamps(left_timestamps, len(left_paths))
    right_ts = _load_timestamps(right_timestamps, len(right_paths))

    if left_ts is not None and right_ts is not None:
        matches = match_timestamps(left_ts, right_ts, max_delta_s=max_delta_s)
        pairs = [(left_paths[i], right_paths[j]) for i, j, _ in matches]
        deltas = [delta for _, _, delta in matches]
        stats["matched_pairs"] = len(pairs)
        stats["skipped_pairs"] = int(max(len(left_paths), len(right_paths)) - len(pairs))
        stats["mean_delta_s"] = float(np.mean(deltas)) if deltas else 0.0
        stats["max_delta_s"] = float(np.max(deltas)) if deltas else 0.0
        return pairs, stats

    left_by_stem = {path.stem: path for path in left_paths}
    right_by_stem = {path.stem: path for path in right_paths}
    overlap = sorted(set(left_by_stem) & set(right_by_stem))
    if overlap:
        pairs = [(left_by_stem[stem], right_by_stem[stem]) for stem in overlap]
    else:
        pairs = list(zip(left_paths, right_paths))
    stats["matched_pairs"] = len(pairs)
    stats["skipped_pairs"] = int(max(len(left_paths), len(right_paths)) - len(pairs))
    return pairs, stats


def _rectified_epipolar_errors(corners_left: list[np.ndarray], corners_right: list[np.ndarray],
                               K1: np.ndarray, D1: np.ndarray, K2: np.ndarray, D2: np.ndarray,
                               R1: np.ndarray, R2: np.ndarray, P1: np.ndarray, P2: np.ndarray) -> list[float]:
    errors: list[float] = []
    for left, right in zip(corners_left, corners_right):
        left_rect = cv2.undistortPoints(left, K1, D1, R=R1, P=P1)
        right_rect = cv2.undistortPoints(right, K2, D2, R=R2, P=P2)
        delta_y = left_rect[:, 0, 1] - right_rect[:, 0, 1]
        errors.extend(np.abs(delta_y).astype(float).tolist())
    return errors


def calibrate_stereo_pair(pair_name: str, left_dir: str | Path, right_dir: str | Path,
                          left_intrinsic_path: str | Path, right_intrinsic_path: str | Path,
                          pattern_cfg: dict[str, Any], output_yaml: str | Path,
                          output_maps: str | Path, report_yaml: str | Path | None = None,
                          preview_image_path: str | Path | None = None,
                          left_timestamps: str | Path | None = None,
                          right_timestamps: str | Path | None = None,
                          max_delta_s: float = 0.04) -> dict[str, Any]:
    pattern = normalize_pattern_config(pattern_cfg)
    pairs, sync_stats = pair_image_paths(left_dir, right_dir, left_timestamps, right_timestamps, max_delta_s)
    if not pairs:
        raise RuntimeError("No stereo image pairs were matched.")

    left_intrinsic = load_intrinsic(left_intrinsic_path)
    right_intrinsic = load_intrinsic(right_intrinsic_path)
    K1 = np.asarray(left_intrinsic["K"], dtype=np.float64)
    D1 = np.asarray(left_intrinsic["D"], dtype=np.float64).reshape(-1, 1)
    K2 = np.asarray(right_intrinsic["K"], dtype=np.float64)
    D2 = np.asarray(right_intrinsic["D"], dtype=np.float64).reshape(-1, 1)
    image_size = tuple(int(v) for v in left_intrinsic["image_size"])

    object_points = []
    corners_left: list[np.ndarray] = []
    corners_right: list[np.ndarray] = []
    object_points_template = build_object_points(pattern)
    preview_pair: tuple[np.ndarray, np.ndarray] | None = None
    failure_counter: Counter[str] = Counter()

    for left_path, right_path in pairs:
        left_img = cv2.imread(str(left_path))
        right_img = cv2.imread(str(right_path))
        if left_img is None or right_img is None:
            continue
        found_left, left_corners, left_diag = detect_chessboard(left_img, pattern)
        found_right, right_corners, right_diag = detect_chessboard(right_img, pattern)
        if found_left and found_right and left_corners is not None and right_corners is not None:
            object_points.append(object_points_template.copy())
            corners_left.append(left_corners)
            corners_right.append(right_corners)
            if preview_pair is None:
                preview_pair = (left_img, right_img)
        else:
            for reason in left_diag.get("reasons", []):
                failure_counter[f"left_{reason}"] += 1
            for reason in right_diag.get("reasons", []):
                failure_counter[f"right_{reason}"] += 1

    if len(object_points) < 5:
        raise RuntimeError("Not enough valid stereo chessboard pairs.")

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    stereo_rms, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
        object_points,
        corners_left,
        corners_right,
        K1,
        D1,
        K2,
        D2,
        image_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, image_size, R, T)
    map1_x, map1_y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, image_size, cv2.CV_32FC1)
    map2_x, map2_y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, image_size, cv2.CV_32FC1)

    output_maps_path = Path(output_maps)
    output_maps_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_maps_path, map1_x=map1_x, map1_y=map1_y, map2_x=map2_x, map2_y=map2_y)

    result = {
        "pair_name": pair_name,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "left": {
            "camera_name": left_intrinsic.get("camera_name", "left"),
            "K": K1.tolist(),
            "D": D1.reshape(-1).tolist(),
        },
        "right": {
            "camera_name": right_intrinsic.get("camera_name", "right"),
            "K": K2.tolist(),
            "D": D2.reshape(-1).tolist(),
        },
        "R": R.tolist(),
        "T": T.reshape(-1).tolist(),
        "E": E.tolist(),
        "F": F.tolist(),
        "rms": float(stereo_rms),
        "valid_pairs": len(object_points),
        "rectification": {
            "R1": R1.tolist(),
            "R2": R2.tolist(),
            "P1": P1.tolist(),
            "P2": P2.tolist(),
            "Q": Q.tolist(),
            "roi1": list(map(int, roi1)),
            "roi2": list(map(int, roi2)),
        },
        "rectify_maps_path": str(output_maps_path),
        "sync_stats": sync_stats,
        "failure_stats": dict(failure_counter),
    }
    save_yaml(output_yaml, result)

    epipolar_errors = _rectified_epipolar_errors(corners_left, corners_right, K1, D1, K2, D2, R1, R2, P1, P2)
    if preview_image_path and preview_pair is not None:
        left_img, right_img = preview_pair
        rect_left = cv2.remap(left_img, map1_x, map1_y, cv2.INTER_LINEAR)
        rect_right = cv2.remap(right_img, map2_x, map2_y, cv2.INTER_LINEAR)
        view = np.hstack([rect_left, rect_right])
        for row in range(0, view.shape[0], max(40, view.shape[0] // 15)):
            cv2.line(view, (0, row), (view.shape[1], row), (0, 255, 0), 1)
        preview_path = Path(preview_image_path)
        preview_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(preview_path), view)

    if report_yaml:
        save_yaml(
            report_yaml,
            build_stereo_report(
                pair_name=pair_name,
                valid_pairs=len(object_points),
                total_pairs=len(pairs),
                stereo_rms_px=float(stereo_rms),
                epipolar_errors_px=epipolar_errors,
                baseline_m=float(np.linalg.norm(T.reshape(3))),
                sync_stats=sync_stats,
            ),
        )
    return result


def save_rectified_preview(stereo_yaml: str | Path, left_image_path: str | Path,
                           right_image_path: str | Path, output_path: str | Path) -> None:
    data = load_yaml(stereo_yaml)
    maps = np.load(data["rectify_maps_path"])
    left_img = cv2.imread(str(left_image_path))
    right_img = cv2.imread(str(right_image_path))
    if left_img is None or right_img is None:
        raise FileNotFoundError("Could not read preview pair.")
    rect_left = cv2.remap(left_img, maps["map1_x"], maps["map1_y"], cv2.INTER_LINEAR)
    rect_right = cv2.remap(right_img, maps["map2_x"], maps["map2_y"], cv2.INTER_LINEAR)
    view = np.hstack([rect_left, rect_right])
    for row in range(0, view.shape[0], max(40, view.shape[0] // 15)):
        cv2.line(view, (0, row), (view.shape[1], row), (0, 255, 0), 1)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), view)
