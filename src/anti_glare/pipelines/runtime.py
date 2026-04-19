from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.capture.binding import ROLE_ORDER, make_mosaic
from anti_glare.capture.sources import placeholder_frame, release_sources
from anti_glare.config_io import load_yaml
from anti_glare.detection.bright_spot import detect_bright_spots, draw_detection, draw_detections
from anti_glare.detection.dispatch import detect_target
from anti_glare.detection.triangulation import StereoTriangulator
from anti_glare.display.overlay import SpotOverlayDisplay
from anti_glare.mapping.screen import compute_screen_hit, load_screen_config
from anti_glare.types import DetectionResult, Transform
from anti_glare.utils.smoothing import ema
from anti_glare.utils.ui import wait_for_quit_key

try:  # pragma: no cover - platform-specific convenience
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None


def _load_transform(yaml_path: str | Path, key: str) -> Transform:
    data = load_yaml(yaml_path)
    node = data.get(key)
    if node is None:
        raise RuntimeError(f"Unified calibration does not contain {key}.")
    return Transform(R=np.asarray(node["R"], dtype=np.float64), t=np.asarray(node["t"], dtype=np.float64))


def _default_face_detector() -> dict[str, Any]:
    return {
        "kind": "eye",
        "method": "face_assisted",
        "min_confidence": 0.62,
        "clahe": True,
        "clahe_clip_limit": 2.0,
        "clahe_grid_size": 8,
        "blur_ksize": 5,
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
        "method": "clahe_multi",
        "min_confidence": 0.45,
        "clahe": True,
        "clahe_clip_limit": 2.0,
        "clahe_grid_size": 8,
        "blur_ksize": 3,
        "downscale": 0.85,
        "threshold": 235,
        "adaptive_threshold": True,
        "adaptive_percentile": 99.2,
        "local_contrast": True,
        "contrast_kernel": 33,
        "contrast_sigma": 0.0,
        "contrast_threshold": 7,
        "contrast_adaptive_threshold": True,
        "contrast_adaptive_percentile": 99.0,
        "min_response_peak": 6.0,
        "min_peak_to_mean_ratio": 1.07,
        "min_area": 18,
        "max_area": 2500,
        "min_aspect_ratio": 0.35,
        "max_aspect_ratio": 3.5,
        "morph_kernel": 5,
        "morph_iterations": 2,
        "max_candidates": 6,
        "max_peaks_per_component": 3,
        "min_peak_distance_px": 6.0,
        "peak_kernel": 7,
        "peak_window_radius": 8,
        "peak_relative_threshold": 0.88,
        "peak_window_floor_ratio": 0.72,
        "confidence_scale": 55,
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


def _console_requested_exit() -> bool:
    if msvcrt is None:
        return False
    requested = False
    while msvcrt.kbhit():
        key = msvcrt.getwch()
        if key in {"q", "Q", "\x1b"}:
            requested = True
    return requested


def _failed_detection(reason: str, method: str) -> DetectionResult:
    return DetectionResult(success=False, point=None, confidence=0.0, method=method, reason=reason)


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

    detector_face = runtime_cfg.get("detectors", {}).get("face", _default_face_detector())
    detector_light = runtime_cfg.get("detectors", {}).get("light", _default_light_detector())
    matching_cfg = runtime_cfg.get("matching", {})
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

    overlay = SpotOverlayDisplay(screen_cfg.get("display", {}))
    preview_window = "runtime_preview"
    if show_preview:
        cv2.namedWindow(preview_window, cv2.WINDOW_NORMAL)

    face_world_smooth: np.ndarray | None = None
    pixel_smooth: list[np.ndarray] = []
    missing_face_frames = 0
    roles = ROLE_ORDER.copy()

    try:
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="runtime") as executor:
            while True:
                if overlay.should_close() or _console_requested_exit():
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
                det_light_left = [_failed_detection("camera_missing", method="clahe_multi")]
                det_light_right = [_failed_detection("camera_missing", method="clahe_multi")]

                if face_packets_ready and frame_face_left is not None and frame_face_right is not None:
                    future_face_left = executor.submit(detect_target, frame_face_left, detector_face, "eye")
                    future_face_right = executor.submit(detect_target, frame_face_right, detector_face, "eye")
                    det_face_left = future_face_left.result()
                    det_face_right = future_face_right.result()
                if light_packets_ready and frame_light_left is not None and frame_light_right is not None:
                    future_light_left = executor.submit(detect_bright_spots, frame_light_left, detector_light)
                    future_light_right = executor.submit(detect_bright_spots, frame_light_right, detector_light)
                    det_light_left = future_light_left.result()
                    det_light_right = future_light_right.result()

                face_reason = "camera_missing" if not face_packets_ready else "face_missing"
                light_reason = "camera_missing" if not light_packets_ready else "no_light_matches"

                if face_packets_ready:
                    tri_face = face_triangulator.triangulate(det_face_left, det_face_right)
                    if tri_face.success and tri_face.point_3d is not None:
                        face_world = T_face_to_world.apply(tri_face.point_3d)
                        face_reason = "ok"
                    else:
                        face_world = None
                        face_reason = tri_face.reason or "face_missing"
                else:
                    face_world = None

                if light_packets_ready:
                    light_matches = light_triangulator.match_and_triangulate(det_light_left, det_light_right, matching_cfg)
                    if light_matches:
                        light_reason = "ok"
                else:
                    light_matches = []

                if face_world is not None:
                    face_world_smooth = ema(face_world_smooth, face_world, alpha_3d)
                    missing_face_frames = 0
                else:
                    missing_face_frames += 1
                    if missing_face_frames > max_missing_face_frames:
                        face_world_smooth = None
                        pixel_smooth = []
                face_is_held = face_world is None and face_world_smooth is not None

                valid_pixels: list[tuple[float, float]] = []
                last_reason = "hidden"
                if face_world_smooth is not None:
                    for match in light_matches:
                        if not match.triangulation.success or match.triangulation.point_3d is None:
                            continue
                        light_world = T_light_to_world.apply(match.triangulation.point_3d)
                        hit = compute_screen_hit(face_world_smooth, light_world, screen_cfg)
                        if hit.valid and hit.pixel is not None:
                            valid_pixels.append(hit.pixel)
                        elif hit.reason:
                            last_reason = hit.reason

                if missing_roles:
                    last_reason = f"camera_missing:{','.join(missing_roles)}"

                pixel_smooth = _smooth_pixel_list(pixel_smooth, valid_pixels, alpha_px)
                overlay_pixels = [(float(pixel[0]), float(pixel[1])) for pixel in pixel_smooth]
                if face_world_smooth is None:
                    status_text = face_reason
                    if missing_roles:
                        status_text = f"{status_text} camera_missing:{','.join(missing_roles)}"
                    overlay.update(None, status_text=status_text)
                elif overlay_pixels:
                    status_text = f"hits={len(overlay_pixels)}"
                    if face_is_held:
                        status_text += " face_held"
                    if missing_roles:
                        status_text += " camera_partial"
                    overlay.update(overlay_pixels, status_text=status_text)
                else:
                    status_text = last_reason if light_matches else light_reason
                    if face_is_held:
                        status_text += " face_held"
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
                            else draw_detections(frame_light_left, det_light_left, "light_left")
                        ),
                        "light_right": (
                            placeholder_frame((360, 640, 3), "light_right: reconnecting")
                            if frame_light_right is None
                            else draw_detections(frame_light_right, det_light_right, "light_right")
                        ),
                    }
                    mosaic = make_mosaic(frames, ROLE_ORDER)
                    cv2.putText(mosaic, status_text, (20, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    cv2.putText(
                        mosaic,
                        f"light matches={len(light_matches)} detections=({len([d for d in det_light_left if d.success])}, {len([d for d in det_light_right if d.success])})",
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
                    if wait_for_quit_key():
                        break
                elif missing_roles and idle_sleep_s > 0.0:
                    time.sleep(idle_sleep_s)
    finally:
        overlay.close()
        if show_preview:
            cv2.destroyWindow(preview_window)
        release_sources(sources)
