from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.capture.binding import ROLE_ORDER, make_mosaic
from anti_glare.capture.sources import placeholder_frame, release_sources
from anti_glare.config_io import load_yaml, save_yaml
from anti_glare.detection.bright_spot import draw_detection
from anti_glare.detection.dispatch import detect_target
from anti_glare.detection.eye_center import EYE_POINT_KEYS, eye_points_from_detection
from anti_glare.detection.triangulation import StereoTriangulator
from anti_glare.display.overlay import SpotOverlayDisplay
from anti_glare.mapping.screen import compute_screen_hit, load_screen_config
from anti_glare.types import DetectionResult, Transform
from anti_glare.utils.smoothing import ema
from anti_glare.utils.ui import is_quit_key

try:  # pragma: no cover - platform-specific convenience
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None


SCREEN_ADJUST_KEYS = {
    "x": np.asarray([1.0, 0.0, 0.0], dtype=np.float64),
    "X": np.asarray([-1.0, 0.0, 0.0], dtype=np.float64),
    "y": np.asarray([0.0, 1.0, 0.0], dtype=np.float64),
    "Y": np.asarray([0.0, -1.0, 0.0], dtype=np.float64),
    "z": np.asarray([0.0, 0.0, 1.0], dtype=np.float64),
    "Z": np.asarray([0.0, 0.0, -1.0], dtype=np.float64),
}


def _load_transform(yaml_path: str | Path, key: str) -> Transform:
    data = load_yaml(yaml_path)
    node = data.get(key)
    if node is None:
        raise RuntimeError(f"Unified calibration does not contain {key}.")
    return Transform(R=np.asarray(node["R"], dtype=np.float64), t=np.asarray(node["t"], dtype=np.float64))


def _default_face_detector() -> dict[str, Any]:
    return {
        "kind": "eye",
        "method": "yunet_eyes",
        "min_confidence": 0.62,
        "yunet_model_path": "models/face_detection_yunet_2023mar.onnx",
        "yunet_score_threshold": 0.60,
        "yunet_nms_threshold": 0.30,
        "yunet_top_k": 5000,
        "clahe": True,
        "clahe_clip_limit": 2.0,
        "clahe_grid_size": 8,
        "blur_ksize": 5,
        "pupil_region_height_ratio": 0.82,
        "pupil_horizontal_pad_ratio": 0.38,
        "pupil_upper_pad_ratio": 0.70,
        "pupil_lower_pad_ratio": 0.55,
        "pupil_refine_alpha": 0.82,
        "pupil_max_shift_ratio": 0.45,
        "disagreement_threshold_px": 12.0,
        "disagreement_ratio": 0.08,
        "eye_band_top_ratio": 0.24,
        "eye_band_bottom_ratio": 0.64,
        "eye_side_margin_ratio": 0.08,
        "eye_inner_gap_ratio": 0.12,
        "eye_expected_vertical_ratio": 0.56,
        "eye_score_percentile": 86.0,
        "eye_region_kernel": 3,
        "face_expected_eye_ratio": 0.44,
        "face": {
            "downscale": 0.5,
            "cascade": "haarcascade_frontalface_default.xml",
            "scale_factor": 1.12,
            "min_neighbors": 6,
            "min_size": 90,
        },
        "eye_cascade": {
            "cascade": "haarcascade_eye_tree_eyeglasses.xml",
            "scale_factor": 1.08,
            "min_neighbors": 6,
            "min_width": 22,
            "min_height": 14,
        },
    }


def _default_light_detector() -> dict[str, Any]:
    return {
        "kind": "light",
        "method": "global_threshold",
        "min_confidence": 0.45,
        "median_blur_ksize": 3,
        "blur_ksize": 0,
        "downscale": 0.25,
        "crop_margin_ratio": 0.05,
        "threshold_update_interval": 10,
        "threshold_k": 2.0,
        "threshold_min": 180.0,
        "threshold_max": 254.0,
        "seed_percentile": 99.7,
        "seed_percentile_margin": 2.0,
        "expand_k": 1.0,
        "expand_min": 150.0,
        "expand_max": 245.0,
        "use_local_contrast": False,
        "local_background_ksize": 41,
        "min_local_contrast": 8.0,
        "min_expand_local_contrast": 2.0,
        "seed_close_kernel": 3,
        "expand_padding": 6,
        "expand_connect_kernel": 3,
        "min_area": 5,
        "max_area": 5000,
        "max_candidates": 6,
        "confidence_scale": 48,
    }


def _smooth_pixel_list(
    previous: list[np.ndarray] | None,
    current: list[tuple[float, float]],
    alpha: float,
) -> list[np.ndarray]:
    current_arrays = [np.asarray(pixel, dtype=np.float64) for pixel in sorted(current, key=lambda item: item[0])]
    if not current_arrays:
        return []
    if not previous:
        return current_arrays
    count = min(len(previous), len(current_arrays))
    smoothed = [ema(previous[idx], current_arrays[idx], alpha) for idx in range(count)]
    if len(current_arrays) > count:
        smoothed.extend(current_arrays[count:])
    return smoothed


def _console_key_events() -> list[str]:
    if msvcrt is None:
        return []
    events: list[str] = []
    while msvcrt.kbhit():
        key = msvcrt.getwch()
        if key in {"\x00", "\xe0"}:
            if msvcrt.kbhit():
                msvcrt.getwch()
            continue
        events.append(key)
    return events


def _is_quit_event(key: str) -> bool:
    return key in {"q", "Q", "\x1b", "Escape"}


def _cv2_key_event(key_code: int) -> str | None:
    if key_code == 255:
        return None
    if key_code == 27:
        return "\x1b"
    if 0 <= key_code <= 0x10FFFF:
        try:
            return chr(key_code)
        except ValueError:
            return None
    return None


def _screen_corners(screen_cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    corners = screen_cfg["screen"]["corners_world"]
    return {name: np.asarray(corners[name], dtype=np.float64) for name in ("C0", "C1", "C2", "C3")}


def _translate_screen(screen_cfg: dict[str, Any], delta: np.ndarray) -> None:
    corners = _screen_corners(screen_cfg)
    for name, corner in corners.items():
        screen_cfg["screen"]["corners_world"][name] = (corner + delta).tolist()


def _save_screen_corners(screen_yaml: str | Path, screen_cfg: dict[str, Any]) -> None:
    saved_cfg = load_yaml(screen_yaml)
    saved_cfg.setdefault("screen", {})
    saved_cfg["screen"]["width_px"] = int(screen_cfg["screen"]["width_px"])
    saved_cfg["screen"]["height_px"] = int(screen_cfg["screen"]["height_px"])
    saved_cfg["screen"]["corners_world"] = {
        name: np.asarray(value, dtype=np.float64).tolist()
        for name, value in screen_cfg["screen"]["corners_world"].items()
    }
    save_yaml(screen_yaml, saved_cfg)


def _handle_screen_adjustment_keys(
    keys: list[str],
    screen_cfg: dict[str, Any],
    screen_yaml: str | Path,
    step_m: float,
) -> tuple[bool, np.ndarray, str | None]:
    requested_exit = False
    total_delta = np.zeros(3, dtype=np.float64)
    message: str | None = None
    for key in keys:
        if _is_quit_event(key):
            requested_exit = True
            continue
        if key in SCREEN_ADJUST_KEYS:
            delta = SCREEN_ADJUST_KEYS[key] * step_m
            _translate_screen(screen_cfg, delta)
            total_delta += delta
            message = f"screen moved ({delta[0]:+.3f}, {delta[1]:+.3f}, {delta[2]:+.3f}) m"
        elif key in {"s", "S"}:
            _save_screen_corners(screen_yaml, screen_cfg)
            message = f"screen saved to {screen_yaml}"
    return requested_exit, total_delta, message


def _with_screen_adjustment_status(
    status_text: str,
    enabled: bool,
    offset: np.ndarray,
    message: str | None,
) -> str:
    if not enabled:
        return status_text
    adjusted = (
        f"{status_text} screen_offset="
        f"({offset[0]:+.3f},{offset[1]:+.3f},{offset[2]:+.3f})m"
    )
    if message:
        adjusted = f"{adjusted} {message}"
    return adjusted


def _failed_detection(reason: str, method: str) -> DetectionResult:
    return DetectionResult(success=False, point=None, confidence=0.0, method=method, reason=reason)


def _point_detection(base: DetectionResult, point: np.ndarray, label: str) -> DetectionResult:
    return DetectionResult(
        True,
        np.asarray(point, dtype=np.float64),
        base.confidence,
        f"{base.method}:{label}",
        debug={"source_method": base.method, "point_label": label},
    )


def _triangulate_face_eye_worlds(
    triangulator: StereoTriangulator,
    left_detection: DetectionResult,
    right_detection: DetectionResult,
    transform: Transform,
) -> list[np.ndarray]:
    left_eye_points = eye_points_from_detection(left_detection)
    right_eye_points = eye_points_from_detection(right_detection)
    eye_worlds: list[np.ndarray] = []
    for eye_key in EYE_POINT_KEYS:
        left_point = left_eye_points.get(eye_key)
        right_point = right_eye_points.get(eye_key)
        if left_point is None or right_point is None:
            continue
        tri = triangulator.triangulate(
            _point_detection(left_detection, left_point, eye_key),
            _point_detection(right_detection, right_point, eye_key),
        )
        if tri.success and tri.point_3d is not None:
            eye_worlds.append(transform.apply(tri.point_3d))
    return eye_worlds


def _smooth_point_list(
    previous: list[np.ndarray] | None,
    current: list[np.ndarray],
    alpha: float,
) -> list[np.ndarray]:
    if not current:
        return []
    if not previous:
        return [np.asarray(point, dtype=np.float64) for point in current]
    count = min(len(previous), len(current))
    smoothed = [ema(previous[idx], current[idx], alpha) for idx in range(count)]
    if len(current) > count:
        smoothed.extend(np.asarray(point, dtype=np.float64) for point in current[count:])
    return smoothed


def _light_shape_from_detection(detection: DetectionResult, display_cfg: dict[str, Any]) -> list[tuple[float, float]] | None:
    contour = detection.debug.get("contour")
    if not contour or detection.point is None:
        return None
    points = np.asarray(contour, dtype=np.float64).reshape(-1, 2)
    if points.shape[0] < 3:
        return None
    center = np.asarray(detection.point, dtype=np.float64).reshape(2)
    offsets = points - center.reshape(1, 2)
    max_radius = float(np.max(np.linalg.norm(offsets, axis=1)))
    if max_radius <= 1e-6:
        return None
    scale = float(display_cfg.get("light_shape_scale", 1.0))
    min_radius = float(display_cfg.get("min_light_shape_radius_px", 8.0))
    if max_radius * scale < min_radius:
        scale = min_radius / max_radius
    max_points = max(8, int(display_cfg.get("max_light_shape_points", 64)))
    if len(offsets) > max_points:
        step = int(np.ceil(len(offsets) / max_points))
        offsets = offsets[::step]
    return [(float(dx * scale), float(dy * scale)) for dx, dy in offsets]


def _read_sources_parallel(
    sources: dict[str, Any],
    roles: list[str],
    executor: ThreadPoolExecutor,
) -> dict[str, Any]:
    futures: dict[str, Future[Any]] = {role: executor.submit(sources[role].read) for role in roles}
    return {role: future.result() for role, future in futures.items()}


def run_tracking_pipeline(sources: dict[str, Any], face_stereo_yaml: str | Path, light_stereo_yaml: str | Path,
                          unified_yaml: str | Path, screen_yaml: str | Path, runtime_cfg: dict[str, Any]) -> None:
    required_roles = {"face_left", "face_right", "light_left", "light_right"}
    missing = required_roles - set(sources)
    if missing:
        raise KeyError(f"Missing required roles for runtime: {sorted(missing)}")

    unified = load_yaml(unified_yaml)
    if not unified.get("observability_ok", False):
        raise RuntimeError(f"Unified calibration is not observable: {unified.get('reason')}")
    T_face_to_world = _load_transform(unified_yaml, "T_face_to_world")
    T_light_to_world = _load_transform(unified_yaml, "T_light_to_world")
    face_triangulator = StereoTriangulator(face_stereo_yaml)
    light_triangulator = StereoTriangulator(light_stereo_yaml)
    screen_cfg = load_screen_config(screen_yaml)
    display_cfg = dict(screen_cfg.get("display", {}))
    display_cfg.update(runtime_cfg.get("display_override", {}))
    display_cfg["screen_width_px"] = int(screen_cfg["screen"]["width_px"])
    display_cfg["screen_height_px"] = int(screen_cfg["screen"]["height_px"])
    screen_cfg["display"] = display_cfg
    screen_adjustment_enabled = bool(display_cfg.get("screen_adjustment_enabled", False))
    screen_adjustment_step_m = abs(float(display_cfg.get("screen_adjustment_step_m", 0.005)))

    detector_face = runtime_cfg.get("detectors", {}).get("face", _default_face_detector())
    detector_light = runtime_cfg.get("detectors", {}).get("light", _default_light_detector())
    smoothing_cfg = runtime_cfg.get("smoothing", {})
    tracking_cfg = runtime_cfg.get("tracking", {})
    threading_cfg = runtime_cfg.get("threading", {})
    alpha_3d = float(smoothing_cfg.get("alpha_3d", 0.35))
    alpha_px = float(smoothing_cfg.get("alpha_px", 0.35))
    show_preview = bool(runtime_cfg.get("show_preview", True))
    max_missing_face_frames = max(0, int(tracking_cfg.get("max_missing_face_frames", 3)))
    max_workers = max(4, int(threading_cfg.get("max_workers", 8)))
    opencv_num_threads = max(1, int(threading_cfg.get("opencv_num_threads", 1)))
    idle_sleep_s = max(0.0, float(threading_cfg.get("idle_sleep_s", 0.01)))
    cv2.setNumThreads(opencv_num_threads)

    overlay = SpotOverlayDisplay(display_cfg)
    preview_window = "runtime_preview"
    if show_preview:
        cv2.namedWindow(preview_window, cv2.WINDOW_NORMAL)

    face_world_smooth: np.ndarray | None = None
    face_eye_world_smooth: list[np.ndarray] = []
    pixel_smooth: list[np.ndarray] = []
    missing_face_frames = 0
    roles = ROLE_ORDER.copy()
    screen_adjustment_offset = np.zeros(3, dtype=np.float64)
    screen_adjustment_message: str | None = None

    try:
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="runtime") as executor:
            while True:
                if overlay.should_close():
                    break
                input_events = _console_key_events()
                input_events.extend(overlay.pop_key_events())
                if screen_adjustment_enabled:
                    requested_exit, offset_delta, message = _handle_screen_adjustment_keys(
                        input_events,
                        screen_cfg,
                        screen_yaml,
                        screen_adjustment_step_m,
                    )
                    if np.any(offset_delta):
                        screen_adjustment_offset += offset_delta
                        pixel_smooth = []
                    if message:
                        screen_adjustment_message = message
                    if requested_exit:
                        break
                elif any(_is_quit_event(key) for key in input_events):
                    break
                packets = _read_sources_parallel(sources, roles, executor)
                missing_roles = [role for role, packet in packets.items() if packet is None]

                face_packets_ready = packets["face_left"] is not None and packets["face_right"] is not None
                light_packets_ready = packets["light_left"] is not None and packets["light_right"] is not None

                frame_face_left = packets["face_left"].image if packets["face_left"] is not None else None
                frame_face_right = packets["face_right"].image if packets["face_right"] is not None else None
                frame_light_left = packets["light_left"].image if packets["light_left"] is not None else None
                frame_light_right = packets["light_right"].image if packets["light_right"] is not None else None

                det_face_left = _failed_detection("camera_missing", method="eye")
                det_face_right = _failed_detection("camera_missing", method="eye")
                det_light_left = _failed_detection("camera_missing", method=str(detector_light.get("method", "global_threshold")))
                det_light_right = _failed_detection("camera_missing", method=str(detector_light.get("method", "global_threshold")))

                detection_futures: dict[str, Future[DetectionResult]] = {}
                if face_packets_ready and frame_face_left is not None and frame_face_right is not None:
                    detection_futures["face_left"] = executor.submit(detect_target, frame_face_left, detector_face, "eye")
                    detection_futures["face_right"] = executor.submit(detect_target, frame_face_right, detector_face, "eye")
                if light_packets_ready and frame_light_left is not None and frame_light_right is not None:
                    detector_light_left = dict(detector_light)
                    detector_light_left["state_key"] = "runtime_light_left"
                    detector_light_right = dict(detector_light)
                    detector_light_right["state_key"] = "runtime_light_right"
                    detection_futures["light_left"] = executor.submit(
                        detect_target,
                        frame_light_left,
                        detector_light_left,
                        "bright_spot",
                    )
                    detection_futures["light_right"] = executor.submit(
                        detect_target,
                        frame_light_right,
                        detector_light_right,
                        "bright_spot",
                    )
                if "face_left" in detection_futures:
                    det_face_left = detection_futures["face_left"].result()
                    det_face_right = detection_futures["face_right"].result()
                if "light_left" in detection_futures:
                    det_light_left = detection_futures["light_left"].result()
                    det_light_right = detection_futures["light_right"].result()

                face_reason = "camera_missing" if not face_packets_ready else "face_missing"
                light_reason = "camera_missing" if not light_packets_ready else "no_glare_region"

                if face_packets_ready:
                    tri_face = face_triangulator.triangulate(det_face_left, det_face_right)
                    if tri_face.success and tri_face.point_3d is not None:
                        face_world = T_face_to_world.apply(tri_face.point_3d)
                        face_eye_worlds = _triangulate_face_eye_worlds(
                            face_triangulator,
                            det_face_left,
                            det_face_right,
                            T_face_to_world,
                        )
                        face_reason = "ok"
                    else:
                        face_world = None
                        face_eye_worlds = []
                        face_reason = tri_face.reason or "face_missing"
                else:
                    face_world = None
                    face_eye_worlds = []

                light_world: np.ndarray | None = None
                light_shape = None
                if light_packets_ready:
                    tri_light = light_triangulator.triangulate(det_light_left, det_light_right)
                    if tri_light.success and tri_light.point_3d is not None:
                        light_world = T_light_to_world.apply(tri_light.point_3d)
                        light_shape = _light_shape_from_detection(det_light_left, display_cfg)
                        light_reason = "ok"
                    else:
                        light_reason = tri_light.reason or "no_glare_region"

                if face_world is not None:
                    face_world_smooth = ema(face_world_smooth, face_world, alpha_3d)
                    face_eye_world_smooth = _smooth_point_list(face_eye_world_smooth, face_eye_worlds, alpha_3d)
                    missing_face_frames = 0
                else:
                    missing_face_frames += 1
                    if missing_face_frames > max_missing_face_frames:
                        face_world_smooth = None
                        face_eye_world_smooth = []
                        pixel_smooth = []
                face_is_held = face_world is None and face_world_smooth is not None

                valid_pixels: list[tuple[float, float]] = []
                last_reason = "hidden"
                if face_world_smooth is not None and light_world is not None:
                    hit_eye_worlds = face_eye_world_smooth or [face_world_smooth]
                    for eye_world in hit_eye_worlds:
                        hit = compute_screen_hit(eye_world, light_world, screen_cfg)
                        if hit.valid and hit.pixel is not None:
                            valid_pixels.append(hit.pixel)
                        elif hit.reason:
                            last_reason = hit.reason

                if missing_roles:
                    last_reason = f"camera_missing:{','.join(missing_roles)}"

                pixel_smooth = _smooth_pixel_list(pixel_smooth, valid_pixels, alpha_px)
                overlay_pixels = [(float(pixel[0]), float(pixel[1])) for pixel in pixel_smooth]
                overlay_shapes = [light_shape for _ in overlay_pixels] if light_shape else None
                if face_world_smooth is None:
                    status_text = face_reason
                    if missing_roles:
                        status_text = f"{status_text} camera_missing:{','.join(missing_roles)}"
                    status_text = _with_screen_adjustment_status(
                        status_text,
                        screen_adjustment_enabled,
                        screen_adjustment_offset,
                        screen_adjustment_message,
                    )
                    overlay.update(None, status_text=status_text)
                elif overlay_pixels:
                    status_text = f"hits={len(overlay_pixels)}"
                    if face_is_held:
                        status_text += " face_held"
                    if missing_roles:
                        status_text += " camera_partial"
                    status_text = _with_screen_adjustment_status(
                        status_text,
                        screen_adjustment_enabled,
                        screen_adjustment_offset,
                        screen_adjustment_message,
                    )
                    overlay.update(overlay_pixels, status_text=status_text, shapes=overlay_shapes)
                else:
                    status_text = last_reason if light_world is not None else light_reason
                    if face_is_held:
                        status_text += " face_held"
                    status_text = _with_screen_adjustment_status(
                        status_text,
                        screen_adjustment_enabled,
                        screen_adjustment_offset,
                        screen_adjustment_message,
                    )
                    overlay.update(None, status_text=status_text)

                if show_preview:
                    frames = {
                        "face_left": (
                            placeholder_frame((360, 640, 3), "face_left: reconnecting")
                            if frame_face_left is None
                            else draw_detection(frame_face_left, det_face_left, "face_left")
                        ),
                        "face_right": (
                            placeholder_frame((360, 640, 3), "face_right: reconnecting")
                            if frame_face_right is None
                            else draw_detection(frame_face_right, det_face_right, "face_right")
                        ),
                        "light_left": (
                            placeholder_frame((360, 640, 3), "light_left: reconnecting")
                            if frame_light_left is None
                            else draw_detection(frame_light_left, det_light_left, "light_left")
                        ),
                        "light_right": (
                            placeholder_frame((360, 640, 3), "light_right: reconnecting")
                            if frame_light_right is None
                            else draw_detection(frame_light_right, det_light_right, "light_right")
                        ),
                    }
                    mosaic = make_mosaic(frames, ROLE_ORDER)
                    cv2.putText(mosaic, status_text, (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    cv2.putText(
                        mosaic,
                        f"light_det=({int(det_light_left.success)}, {int(det_light_right.success)}) tri={int(light_world is not None)}",
                        (20, 735),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                    )
                    cv2.putText(
                        mosaic,
                        "Press q or Esc in preview/overlay/console to exit.",
                        (20, 770),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )
                    cv2.imshow(preview_window, mosaic)
                    key_event = _cv2_key_event(cv2.waitKey(1) & 0xFF)
                    if key_event is not None:
                        if screen_adjustment_enabled:
                            requested_exit, offset_delta, message = _handle_screen_adjustment_keys(
                                [key_event],
                                screen_cfg,
                                screen_yaml,
                                screen_adjustment_step_m,
                            )
                            if np.any(offset_delta):
                                screen_adjustment_offset += offset_delta
                                pixel_smooth = []
                            if message:
                                screen_adjustment_message = message
                            if requested_exit:
                                break
                        elif is_quit_key(ord(key_event) if len(key_event) == 1 else 0):
                            break
                elif missing_roles and idle_sleep_s > 0.0:
                    time.sleep(idle_sleep_s)
    finally:
        overlay.close()
        if show_preview:
            cv2.destroyWindow(preview_window)
        release_sources(sources)
