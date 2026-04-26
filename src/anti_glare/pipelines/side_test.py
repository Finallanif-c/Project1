from __future__ import annotations

import copy
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.capture.binding import make_mosaic
from anti_glare.capture.sources import open_sources_from_camera_config, placeholder_frame, release_sources
from anti_glare.config_io import load_yaml
from anti_glare.detection.bright_spot import (
    detect_bright_spots,
    detect_bright_spots_debug,
    draw_detection,
    draw_detections,
)
from anti_glare.detection.dispatch import detect_target
from anti_glare.detection.eye_center import EYE_POINT_KEYS, eye_points_array_from_detection, eye_points_from_detection
from anti_glare.detection.triangulation import StereoTriangulator
from anti_glare.types import DetectionResult, Transform
from anti_glare.utils.ui import wait_for_quit_key

SIDE_ROLES = {
    "face": ["face_left", "face_right"],
    "light": ["light_left", "light_right"],
}

LIGHT_DEBUG_STAGE_ORDER: tuple[tuple[str, str], ...] = (
    ("input", "input"),
    ("gray", "gray"),
    ("local_response", "local_response"),
    ("binary_contrast", "binary_contrast"),
    ("binary_seed", "binary_seed"),
    ("binary_expand", "binary_expand"),
    ("binary_final", "binary_final"),
)


def _require_side(side: str) -> str:
    normalized = side.lower()
    if normalized not in SIDE_ROLES:
        raise ValueError(f"Unsupported side '{side}'. Expected one of: {sorted(SIDE_ROLES)}")
    return normalized


def _detector_block(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    block = data.get("detector", data)
    return block if isinstance(block, dict) else {}


def _load_light_detector_cfg(paths_cfg: dict[str, Any]) -> dict[str, Any]:
    detector_cfg_path = Path(str(paths_cfg.get("detector_config", "configs/detector.example.yaml")))
    if detector_cfg_path.exists():
        return _detector_block(load_yaml(detector_cfg_path))

    runtime_cfg_path = Path(str(paths_cfg.get("runtime_config", "configs/runtime.example.yaml")))
    if not runtime_cfg_path.exists():
        return {}

    runtime_cfg = load_yaml(runtime_cfg_path)
    detectors_cfg = runtime_cfg.get("detectors", {})
    if isinstance(detectors_cfg, dict):
        light_cfg = detectors_cfg.get("light")
        if isinstance(light_cfg, dict):
            block = _detector_block(light_cfg)
            if block:
                return block

    return _detector_block(runtime_cfg.get("detector", {}))


def _status_text(
    point_3d: np.ndarray | None,
    valid: bool,
    confidence: float,
    reason: str | None,
    side: str,
    frame_label: str,
) -> str:
    if valid and point_3d is not None:
        return (
            f"{side} {frame_label} xyz = "
            f"({point_3d[0]:.4f}, {point_3d[1]:.4f}, {point_3d[2]:.4f}) m, "
            f"conf={confidence:.2f}"
        )
    return f"{side} {frame_label}: {reason or 'no detection'}"


def _load_unified_transform_for_side(
    unified_yaml_path: str | Path | None,
    side: str,
) -> tuple[Transform, str] | None:
    if unified_yaml_path is None:
        return None
    path = Path(unified_yaml_path)
    if not path.exists():
        return None
    data = load_yaml(path)
    if not data.get("observability_ok", False):
        return None
    key = f"T_{side}_to_world"
    node = data.get(key)
    if not isinstance(node, dict):
        return None
    return (
        Transform(R=np.asarray(node["R"], dtype=np.float64), t=np.asarray(node["t"], dtype=np.float64)),
        str(data.get("world_frame", "unified_world_frame")),
    )


def _eye_detection(base: DetectionResult, eye_key: str) -> DetectionResult:
    eye_points = eye_points_from_detection(base)
    point = eye_points.get(eye_key)
    if point is None:
        return DetectionResult(False, None, 0.0, base.method, reason=f"{eye_key}_missing")
    return DetectionResult(
        True,
        point,
        base.confidence,
        f"{base.method}:{eye_key}",
        debug={"source_method": base.method, "eye_key": eye_key},
    )


def _triangulate_eye_points(
    triangulator: StereoTriangulator,
    left_detection: DetectionResult,
    right_detection: DetectionResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points_3d: list[np.ndarray] = []
    confidence: list[float] = []
    success: list[bool] = []
    for eye_key in EYE_POINT_KEYS:
        eye_tri = triangulator.triangulate(
            _eye_detection(left_detection, eye_key),
            _eye_detection(right_detection, eye_key),
        )
        points_3d.append(
            np.asarray(eye_tri.point_3d if eye_tri.point_3d is not None else [np.nan, np.nan, np.nan], dtype=np.float64)
        )
        confidence.append(float(eye_tri.confidence))
        success.append(bool(eye_tri.success))
    return (
        np.asarray(points_3d, dtype=np.float64),
        np.asarray(confidence, dtype=np.float64),
        np.asarray(success, dtype=bool),
    )


def _apply_test_capture_override(
    camera_cfg: dict[str, Any],
    side: str,
    exposure: float | None = None,
    backlight: float | None = None,
) -> dict[str, Any]:
    if exposure is None and backlight is None:
        return camera_cfg
    updated = copy.deepcopy(camera_cfg)
    for role in SIDE_ROLES[side]:
        device_cfg = updated.get("devices", {}).get(role, {})
        overrides = dict(device_cfg.get("capture_overrides", {}))
        if exposure is not None:
            overrides["exposure"] = float(exposure)
        if backlight is not None:
            overrides["backlight"] = float(backlight)
        if overrides:
            device_cfg["capture_overrides"] = overrides
    return updated


def _to_debug_canvas(stage_key: str, stage_image: np.ndarray, role: str, meta: dict[str, Any]) -> np.ndarray:
    if stage_image.ndim == 2:
        view = cv2.cvtColor(stage_image, cv2.COLOR_GRAY2BGR)
    else:
        view = stage_image.copy()

    if max(view.shape[0], view.shape[1]) > 900:
        scale = 900.0 / float(max(view.shape[0], view.shape[1]))
        view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    lines = [f"{role}: {stage_key}"]
    threshold = meta.get("threshold")
    expand_threshold = meta.get("expand_threshold")
    if threshold is not None and stage_key in {"binary_seed", "binary_expand", "binary_final"}:
        lines.append(f"high={float(threshold):.1f}")
    if expand_threshold is not None and stage_key in {"binary_expand", "binary_final"}:
        lines.append(f"low={float(expand_threshold):.1f}")
    threshold_mean = meta.get("threshold_mean")
    threshold_std = meta.get("threshold_std")
    threshold_std_sqrt = meta.get("threshold_std_sqrt")
    if threshold_mean is not None and stage_key in {"gray", "binary_seed", "binary_expand", "binary_final"}:
        lines.append(f"mean={float(threshold_mean):.1f}")
    if threshold_std is not None and stage_key in {"gray", "binary_seed", "binary_expand", "binary_final"}:
        lines.append(f"std={float(threshold_std):.1f}")
    if threshold_std_sqrt is not None and stage_key in {"gray", "binary_seed", "binary_expand", "binary_final"}:
        lines.append(f"sqrt_std={float(threshold_std_sqrt):.2f}")
    response_mode = meta.get("response_mode")
    if response_mode is not None:
        lines.append(f"mode={response_mode}")
    min_local_contrast = meta.get("min_local_contrast")
    if min_local_contrast is not None and stage_key in {"local_response", "binary_contrast", "binary_seed"}:
        lines.append(f"contrast>={float(min_local_contrast):.1f}")
    frame_index = meta.get("frame_index")
    update_interval = meta.get("threshold_update_interval")
    if frame_index is not None and update_interval is not None:
        lines.append(f"frame={int(frame_index)} / every {int(update_interval)}")

    y = 26
    for line in lines:
        cv2.putText(view, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        cv2.putText(view, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1)
        y += 24
    return view


def _show_light_debug_windows(
    role: str,
    debug_payload: dict[str, Any],
    opened_windows: set[str],
) -> None:
    stages = debug_payload.get("stages", {})
    meta = debug_payload.get("meta", {})
    for stage_key, stage_label in LIGHT_DEBUG_STAGE_ORDER:
        stage_image = stages.get(stage_key)
        if stage_image is None:
            continue
        window_name = f"{role}_{stage_label}_debug"
        canvas = _to_debug_canvas(stage_key, stage_image, role, meta)
        if window_name not in opened_windows:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            opened_windows.add(window_name)
        cv2.imshow(window_name, canvas)


def run_side_local_test(
    side: str,
    camera_config_path: str | Path,
    stereo_yaml_path: str | Path,
    detector_cfg: dict[str, Any],
    output_npz: str | Path | None = None,
    exposure: float | None = None,
    backlight: float | None = None,
    unified_yaml_path: str | Path | None = None,
) -> dict[str, Any]:
    cv2.setNumThreads(1)
    normalized_side = _require_side(side)
    roles = SIDE_ROLES[normalized_side]
    camera_cfg = load_yaml(camera_config_path)
    camera_cfg = _apply_test_capture_override(
        camera_cfg=camera_cfg,
        side=normalized_side,
        exposure=exposure,
        backlight=backlight,
    )
    sources = open_sources_from_camera_config(camera_cfg, roles=roles)
    triangulator = StereoTriangulator(stereo_yaml_path)
    unified_transform = _load_unified_transform_for_side(unified_yaml_path, normalized_side)
    point_transform = unified_transform[0] if unified_transform else None
    coordinate_frame = unified_transform[1] if unified_transform else f"{roles[0]}_camera_frame"
    frame_label = "world" if point_transform is not None else "local"
    window_name = f"{normalized_side}_local_stereo_test"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    timestamps: list[float] = []
    points_3d: list[np.ndarray] = []
    local_points_3d: list[np.ndarray] = []
    left_points: list[np.ndarray] = []
    right_points: list[np.ndarray] = []
    confidences: list[float] = []
    success: list[bool] = []
    left_camera_eye_points: list[np.ndarray] = []
    right_camera_eye_points: list[np.ndarray] = []
    eye_points_3d: list[np.ndarray] = []
    local_eye_points_3d: list[np.ndarray] = []
    eye_confidences: list[np.ndarray] = []
    eye_success: list[np.ndarray] = []

    default_kind = "eye" if normalized_side == "face" else "bright_spot"
    idle_sleep_s = 0.01
    debug_windows: set[str] = set()

    try:
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix=f"{normalized_side}_stereo") as executor:
            while True:
                left_packet_future = executor.submit(sources[roles[0]].read)
                right_packet_future = executor.submit(sources[roles[1]].read)
                left_packet = left_packet_future.result()
                right_packet = right_packet_future.result()

                if left_packet is None or right_packet is None:
                    missing_roles = [
                        role
                        for role, packet in ((roles[0], left_packet), (roles[1], right_packet))
                        if packet is None
                    ]
                    status = f"{normalized_side} {frame_label}: camera_missing:{','.join(missing_roles)}"
                    if left_packet is None:
                        left_view = placeholder_frame((360, 640, 3), f"{roles[0]}: reconnecting")
                    else:
                        left_view = left_packet.image.copy()
                        cv2.putText(left_view, roles[0], (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    if right_packet is None:
                        right_view = placeholder_frame((360, 640, 3), f"{roles[1]}: reconnecting")
                    else:
                        right_view = right_packet.image.copy()
                        cv2.putText(right_view, roles[1], (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    frames = {roles[0]: left_view, roles[1]: right_view}
                    mosaic = make_mosaic(frames, roles)
                    cv2.putText(mosaic, status, (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    cv2.putText(
                        mosaic,
                        f"Frame: {coordinate_frame}. Press q or Esc to exit.",
                        (20, 735),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )
                    cv2.imshow(window_name, mosaic)
                    if wait_for_quit_key():
                        break
                    if idle_sleep_s > 0.0:
                        time.sleep(idle_sleep_s)
                    continue

                if normalized_side == "light":
                    detector_cfg_left = dict(detector_cfg)
                    detector_cfg_left["state_key"] = f"{roles[0]}_debug"
                    detector_cfg_right = dict(detector_cfg)
                    detector_cfg_right["state_key"] = f"{roles[1]}_debug"
                    left_candidates_future = executor.submit(detect_bright_spots_debug, left_packet.image, detector_cfg_left)
                    right_candidates_future = executor.submit(detect_bright_spots_debug, right_packet.image, detector_cfg_right)
                    left_candidates, left_debug = left_candidates_future.result()
                    right_candidates, right_debug = right_candidates_future.result()
                    _show_light_debug_windows(roles[0], left_debug, debug_windows)
                    _show_light_debug_windows(roles[1], right_debug, debug_windows)
                    left_detection = next(
                        (item for item in left_candidates if item.success and item.point is not None),
                        left_candidates[0],
                    )
                    right_detection = next(
                        (item for item in right_candidates if item.success and item.point is not None),
                        right_candidates[0],
                    )
                    tri = triangulator.triangulate(left_detection, right_detection)
                    light_status = f"det=({int(left_detection.success)}, {int(right_detection.success)})"
                else:
                    left_detection_future = executor.submit(detect_target, left_packet.image, detector_cfg, default_kind)
                    right_detection_future = executor.submit(detect_target, right_packet.image, detector_cfg, default_kind)
                    left_detection = left_detection_future.result()
                    right_detection = right_detection_future.result()
                    tri = triangulator.triangulate(left_detection, right_detection)
                    light_status = None

                timestamp = float(0.5 * (left_packet.timestamp + right_packet.timestamp))
                timestamps.append(timestamp)
                left_points.append(
                    np.asarray(left_detection.point if left_detection.point is not None else [-1.0, -1.0], dtype=np.float64)
                )
                right_points.append(
                    np.asarray(right_detection.point if right_detection.point is not None else [-1.0, -1.0], dtype=np.float64)
                )
                local_point_3d = np.asarray(
                    tri.point_3d if tri.point_3d is not None else [np.nan, np.nan, np.nan],
                    dtype=np.float64,
                )
                point_3d = point_transform.apply(local_point_3d) if tri.success and point_transform is not None else local_point_3d
                local_points_3d.append(local_point_3d)
                points_3d.append(np.asarray(point_3d, dtype=np.float64))
                confidences.append(float(tri.confidence))
                success.append(bool(tri.success))
                if normalized_side == "face":
                    left_camera_eye_points.append(eye_points_array_from_detection(left_detection))
                    right_camera_eye_points.append(eye_points_array_from_detection(right_detection))
                    eye_xyz, eye_conf, eye_ok = _triangulate_eye_points(triangulator, left_detection, right_detection)
                    local_eye_points_3d.append(eye_xyz)
                    if point_transform is not None:
                        eye_xyz = point_transform.apply(eye_xyz)
                    eye_points_3d.append(eye_xyz)
                    eye_confidences.append(eye_conf)
                    eye_success.append(eye_ok)

                status = _status_text(point_3d, tri.success, tri.confidence, tri.reason, normalized_side, frame_label)
                if normalized_side == "face" and eye_success:
                    status = f"{status}, eyes={int(np.sum(eye_success[-1]))}/2"
                if normalized_side == "light":
                    left_view = draw_detections(left_packet.image, left_candidates, roles[0])
                    right_view = draw_detections(right_packet.image, right_candidates, roles[1])
                    status = f"{status}, {light_status}"
                else:
                    left_view = draw_detection(left_packet.image, left_detection, roles[0])
                    right_view = draw_detection(right_packet.image, right_detection, roles[1])
                frames = {roles[0]: left_view, roles[1]: right_view}
                mosaic = make_mosaic(frames, roles)
                cv2.putText(mosaic, status, (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(
                    mosaic,
                    f"Frame: {coordinate_frame}. Press q or Esc to exit.",
                    (20, 735),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow(window_name, mosaic)
                if wait_for_quit_key():
                    break
    finally:
        for debug_window in debug_windows:
            try:
                cv2.destroyWindow(debug_window)
            except cv2.error:
                pass
        cv2.destroyWindow(window_name)
        release_sources(sources)

    result = {
        "side": normalized_side,
        "frame": coordinate_frame,
        "local_frame": f"{roles[0]}_camera_frame",
        "using_unified_coordinates": bool(point_transform is not None),
        "num_frames": len(timestamps),
        "num_valid_points": int(np.sum(np.asarray(success, dtype=np.int32))),
    }
    if point_transform is not None and unified_yaml_path is not None:
        result["unified_yaml"] = str(unified_yaml_path)
    if output_npz:
        output_path = Path(output_npz)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_path,
            timestamps=np.asarray(timestamps, dtype=np.float64),
            points_3d=np.asarray(points_3d, dtype=np.float64),
            local_points_3d=np.asarray(local_points_3d, dtype=np.float64),
            left_points=np.asarray(left_points, dtype=np.float64),
            right_points=np.asarray(right_points, dtype=np.float64),
            confidence=np.asarray(confidences, dtype=np.float64),
            success=np.asarray(success, dtype=bool),
            frame=np.asarray([coordinate_frame]),
            local_frame=np.asarray([f"{roles[0]}_camera_frame"]),
            using_unified_coordinates=np.asarray([bool(point_transform is not None)]),
            eye_labels=np.asarray(EYE_POINT_KEYS, dtype=str),
            left_camera_eye_points=np.asarray(left_camera_eye_points, dtype=np.float64),
            right_camera_eye_points=np.asarray(right_camera_eye_points, dtype=np.float64),
            eye_points_3d=np.asarray(eye_points_3d, dtype=np.float64),
            local_eye_points_3d=np.asarray(local_eye_points_3d, dtype=np.float64),
            eye_confidence=np.asarray(eye_confidences, dtype=np.float64),
            eye_success=np.asarray(eye_success, dtype=bool),
        )
        result["output_npz"] = str(output_path)
    return result


def quick_test_side(
    workflow_config_path: str | Path,
    side: str,
    output_npz: str | Path | None = None,
    exposure: float | None = None,
    backlight: float | None = None,
) -> dict[str, Any]:
    cfg = load_yaml(workflow_config_path)
    normalized_side = _require_side(side)
    paths_cfg = cfg.get("paths", {})
    camera_config_path = Path(str(paths_cfg.get("camera_config", "configs/cameras.yaml")))
    unified_yaml_path = Path(str(paths_cfg.get("unified_yaml", "data/simple/unified/unified_transform.yaml")))
    if normalized_side == "face":
        stereo_yaml_path = Path(str(cfg.get("paths", {}).get("face_stereo_yaml", "data/simple/calib/face/face_pair_extrinsic.yaml")))
        detector_cfg = _detector_block(
            load_yaml(Path(str(paths_cfg.get("eye_detector_config", "configs/eye_detector.example.yaml"))))
        )
    else:
        stereo_yaml_path = Path(str(cfg.get("paths", {}).get("light_stereo_yaml", "data/simple/calib/light/light_pair_extrinsic.yaml")))
        detector_cfg = _load_light_detector_cfg(paths_cfg)
    return run_side_local_test(
        side=normalized_side,
        camera_config_path=camera_config_path,
        stereo_yaml_path=stereo_yaml_path,
        detector_cfg=detector_cfg,
        output_npz=output_npz,
        exposure=exposure,
        backlight=backlight,
        unified_yaml_path=unified_yaml_path,
    )
