from __future__ import annotations

from functools import lru_cache
import threading
from typing import Any

import cv2
import numpy as np

from anti_glare.types import DetectionResult

_THREAD_LOCAL = threading.local()


def _thread_cache(name: str) -> dict[tuple[Any, ...], Any]:
    cache = getattr(_THREAD_LOCAL, name, None)
    if cache is None:
        cache = {}
        setattr(_THREAD_LOCAL, name, cache)
    return cache


def _crop_roi(image: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int]]:
    roi = cfg.get("roi")
    if not roi:
        return image, (0, 0)
    x, y, w, h = [int(v) for v in roi]
    x = max(0, x)
    y = max(0, y)
    return image[y:y + h, x:x + w], (x, y)


def _clahe(clip_limit: float, tile_w: int, tile_h: int) -> cv2.CLAHE:
    cache = _thread_cache("clahe_cache")
    key = (float(clip_limit), int(tile_w), int(tile_h))
    clahe = cache.get(key)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_w, tile_h))
        cache[key] = clahe
    return clahe


@lru_cache(maxsize=16)
def _rect_kernel(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))


def _resize_for_speed(image: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, float]:
    downscale = float(cfg.get("downscale", 1.0))
    if 0.0 < downscale < 1.0:
        resized = cv2.resize(image, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
        return resized, 1.0 / downscale
    return image, 1.0


def _odd_kernel_size(value: int, minimum: int = 3) -> int:
    kernel_size = max(minimum, int(value))
    if kernel_size % 2 == 0:
        kernel_size += 1
    return kernel_size


def _to_gray(image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    if bool(cfg.get("clahe", False)):
        grid = int(cfg.get("clahe_grid_size", 8))
        grid = max(1, grid)
        gray = _clahe(float(cfg.get("clahe_clip_limit", 2.0)), grid, grid).apply(gray)
    blur = int(cfg.get("blur_ksize", 5))
    if blur > 1:
        if blur % 2 == 0:
            blur += 1
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    return gray


def _stage_copy(image: np.ndarray) -> np.ndarray:
    return image.copy()


def _component_weighted_centroid(component_mask: np.ndarray, gray_patch: np.ndarray) -> np.ndarray:
    yy, xx = np.indices(component_mask.shape, dtype=np.float64)
    weights = gray_patch.astype(np.float64) * component_mask.astype(np.float64)
    total = float(np.sum(weights))
    if total <= 1e-9:
        ys, xs = np.nonzero(component_mask)
        if len(xs) == 0:
            return np.array([0.0, 0.0], dtype=np.float64)
        return np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64)
    return np.array(
        [
            float(np.sum(xx * weights) / total),
            float(np.sum(yy * weights) / total),
        ],
        dtype=np.float64,
    )


def _restore_point(point: np.ndarray, offset: tuple[int, int], scale_back: float) -> np.ndarray:
    return point * scale_back + np.asarray(offset, dtype=np.float64)


def _adaptive_threshold(gray: np.ndarray, cfg: dict[str, Any]) -> int:
    base_threshold = int(cfg.get("threshold", 210))
    if not bool(cfg.get("adaptive_threshold", True)):
        return min(max(base_threshold, 0), 255)
    percentile = min(max(float(cfg.get("adaptive_percentile", 99.2)), 50.0), 100.0)
    adaptive = int(np.percentile(gray, percentile))
    threshold = max(base_threshold, adaptive)
    return min(max(threshold, 0), 255)


def _response_threshold(response: np.ndarray, cfg: dict[str, Any], using_local_contrast: bool) -> int:
    if using_local_contrast:
        base_threshold = int(cfg.get("contrast_threshold", 7))
        adaptive_enabled = bool(cfg.get("contrast_adaptive_threshold", True))
        percentile = min(max(float(cfg.get("contrast_adaptive_percentile", 99.0)), 60.0), 100.0)
    else:
        base_threshold = int(cfg.get("threshold", 210))
        adaptive_enabled = bool(cfg.get("adaptive_threshold", True))
        percentile = min(max(float(cfg.get("adaptive_percentile", 99.2)), 50.0), 100.0)

    if not adaptive_enabled:
        return min(max(base_threshold, 0), 255)

    adaptive_value = int(np.percentile(response, percentile))
    threshold = max(base_threshold, adaptive_value)
    return min(max(threshold, 0), 255)


def _build_response_map(gray: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, bool, dict[str, Any]]:
    use_local_contrast = bool(cfg.get("local_contrast", False))
    if not use_local_contrast:
        return gray, False, {"response_mode": "intensity"}

    kernel_size = _odd_kernel_size(int(cfg.get("contrast_kernel", 31)), minimum=5)
    sigma = max(0.0, float(cfg.get("contrast_sigma", 0.0)))
    background = cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigma)
    response = cv2.subtract(gray, background)

    if bool(cfg.get("contrast_normalize", False)):
        response = cv2.normalize(response, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    if bool(cfg.get("contrast_clahe", False)):
        clip_limit = float(cfg.get("contrast_clahe_clip_limit", 1.6))
        grid = max(1, int(cfg.get("contrast_clahe_grid_size", 8)))
        response = _clahe(clip_limit, grid, grid).apply(response)

    return response, True, {
        "response_mode": "local_contrast",
        "contrast_kernel": int(kernel_size),
        "contrast_sigma": float(sigma),
    }


def _filter_min_confidence(detections: list[DetectionResult], detector_cfg: dict[str, Any]) -> list[DetectionResult]:
    min_confidence = float(detector_cfg.get("min_confidence", 0.0))
    if min_confidence <= 0.0:
        return detections

    filtered = [
        detection
        for detection in detections
        if not detection.success or detection.point is None or detection.confidence >= min_confidence
    ]
    successful = [detection for detection in filtered if detection.success and detection.point is not None]
    if successful:
        return filtered

    return [
        DetectionResult(
            False,
            None,
            0.0,
            str(detector_cfg.get("method", "unknown")).lower(),
            debug={"min_confidence": min_confidence},
            reason="low_confidence",
        )
    ]


def _detect_bright_spots_impl(
    image: np.ndarray,
    detector_cfg: dict[str, Any],
    return_debug: bool = False,
) -> tuple[list[DetectionResult], dict[str, Any] | None]:
    method = str(detector_cfg.get("method", "threshold")).lower()
    cropped, offset = _crop_roi(image, detector_cfg)
    resized, scale_back = _resize_for_speed(cropped, detector_cfg)
    gray = _to_gray(resized, detector_cfg)
    debug_payload: dict[str, Any] | None = None
    if return_debug:
        debug_payload = {
            "method": method,
            "stages": {
                "input": _stage_copy(resized),
                "gray": _stage_copy(gray),
            },
            "meta": {
                "roi_offset": [int(offset[0]), int(offset[1])],
                "scale_back": float(scale_back),
            },
        }
    if gray.size == 0:
        detections = [DetectionResult(False, None, 0.0, method, reason="empty_roi")]
        return detections, debug_payload
    if method in {"clahe_multi", "multi_threshold", "lights"}:
        detections = _filter_min_confidence(
            _detect_clahe_multi(
                gray,
                offset,
                scale_back,
                detector_cfg,
                debug_payload=debug_payload,
            ),
            detector_cfg,
        )
        return detections, debug_payload
    if method == "threshold":
        detection = _detect_threshold(gray, offset, method, detector_cfg, scale_back=scale_back)
        detections = _filter_min_confidence([detection], detector_cfg)
        if debug_payload is not None:
            threshold = int(detector_cfg.get("threshold", 220))
            _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
            debug_payload["stages"]["binary_threshold"] = _stage_copy(binary)
            debug_payload["meta"]["threshold"] = float(threshold)
            debug_payload["meta"]["response_mode"] = "intensity"
        return detections, debug_payload
    if method in {"max_response", "brightest"}:
        detections = _filter_min_confidence(
            [_detect_max_response(gray, offset, method, detector_cfg, scale_back=scale_back)],
            detector_cfg,
        )
        if debug_payload is not None:
            debug_payload["meta"]["response_mode"] = "intensity"
        return detections, debug_payload
    if method == "blob":
        detections = _filter_min_confidence(
            [_detect_blob(gray, offset, method, detector_cfg, scale_back=scale_back)],
            detector_cfg,
        )
        if debug_payload is not None:
            debug_payload["meta"]["response_mode"] = "intensity"
        return detections, debug_payload
    raise ValueError(f"Unsupported bright spot detection method: {method}")


def detect_bright_spots(image: np.ndarray, detector_cfg: dict[str, Any]) -> list[DetectionResult]:
    detections, _ = _detect_bright_spots_impl(image, detector_cfg, return_debug=False)
    return detections


def detect_bright_spots_debug(image: np.ndarray, detector_cfg: dict[str, Any]) -> tuple[list[DetectionResult], dict[str, Any]]:
    detections, debug_payload = _detect_bright_spots_impl(image, detector_cfg, return_debug=True)
    if debug_payload is None:
        debug_payload = {"method": str(detector_cfg.get("method", "threshold")).lower(), "stages": {}, "meta": {}}
    return detections, debug_payload


def detect_bright_spot(image: np.ndarray, detector_cfg: dict[str, Any]) -> DetectionResult:
    detections = detect_bright_spots(image, detector_cfg)
    successes = [detection for detection in detections if detection.success and detection.point is not None]
    if successes:
        return max(successes, key=lambda detection: detection.confidence)
    return detections[0] if detections else DetectionResult(False, None, 0.0, "unknown", reason="no_detection")


def _detect_clahe_multi(gray: np.ndarray, offset: tuple[int, int], scale_back: float,
                        cfg: dict[str, Any], debug_payload: dict[str, Any] | None = None) -> list[DetectionResult]:
    response, using_local_contrast, response_debug = _build_response_map(gray, cfg)
    threshold = _response_threshold(response, cfg, using_local_contrast=using_local_contrast)
    min_area = float(cfg.get("min_area", 5.0)) / (scale_back * scale_back)
    max_area = float(cfg.get("max_area", 5000.0)) / (scale_back * scale_back)
    min_aspect = float(cfg.get("min_aspect_ratio", 0.2))
    max_aspect = float(cfg.get("max_aspect_ratio", 6.0))
    max_candidates = max(1, int(cfg.get("max_candidates", 12)))
    kernel_size = max(1, int(cfg.get("morph_kernel", 3)))
    min_response_peak = max(0.0, float(cfg.get("min_response_peak", 6.0 if using_local_contrast else 0.0)))
    min_peak_to_mean_ratio = max(1.0, float(cfg.get("min_peak_to_mean_ratio", 1.06 if using_local_contrast else 1.0)))

    _, binary = cv2.threshold(response, threshold, 255, cv2.THRESH_BINARY)
    binary_threshold = _stage_copy(binary)
    if kernel_size > 1:
        kernel = _rect_kernel(kernel_size)
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
            iterations=max(1, int(cfg.get("morph_iterations", 1))),
        )
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    if debug_payload is not None:
        stages = debug_payload.setdefault("stages", {})
        meta = debug_payload.setdefault("meta", {})
        stages["response"] = _stage_copy(response)
        stages["binary_threshold"] = _stage_copy(binary_threshold)
        stages["binary_morph"] = _stage_copy(binary)
        meta["threshold"] = float(threshold)
        meta["response_mode"] = response_debug.get("response_mode", "intensity")
        meta["min_response_peak"] = float(min_response_peak)
        meta["min_peak_to_mean_ratio"] = float(min_peak_to_mean_ratio)
        if "contrast_kernel" in response_debug:
            meta["contrast_kernel"] = int(response_debug["contrast_kernel"])
        if "contrast_sigma" in response_debug:
            meta["contrast_sigma"] = float(response_debug["contrast_sigma"])

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    candidates: list[tuple[float, DetectionResult]] = []
    for label in range(1, num_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if w <= 0 or h <= 0:
            continue
        aspect_ratio = float(w) / float(h)
        if aspect_ratio < min_aspect or aspect_ratio > max_aspect:
            continue
        patch_labels = labels[y:y + h, x:x + w]
        component_mask = patch_labels == label
        if not np.any(component_mask):
            continue
        intensity_patch = gray[y:y + h, x:x + w]
        response_patch = response[y:y + h, x:x + w]
        component_intensity = intensity_patch[component_mask]
        component_response = response_patch[component_mask]
        if component_intensity.size == 0 or component_response.size == 0:
            continue
        response_peak = float(np.max(component_response))
        response_mean = float(np.mean(component_response))
        if response_peak < min_response_peak:
            continue
        if response_peak / max(response_mean, 1e-6) < min_peak_to_mean_ratio:
            continue
        fill_ratio = float(area / max(1.0, float(w * h)))
        bbox = (
            int(round(x * scale_back + offset[0])),
            int(round(y * scale_back + offset[1])),
            int(round(w * scale_back)),
            int(round(h * scale_back)),
        )
        for rank, (local_point, peak_value, local_area) in enumerate(
            _component_peak_centers(response_patch, component_mask, threshold, cfg),
            start=1,
        ):
            point = _restore_point(np.array([local_point[0] + x, local_point[1] + y], dtype=np.float64), offset, scale_back)
            peak_response = float(peak_value / 255.0)
            peak_intensity = float(np.max(component_intensity) / 255.0)
            mean_intensity = float(np.mean(component_intensity) / 255.0)
            original_area = float(local_area * scale_back * scale_back)
            score = (
                (0.55 * peak_response + 0.30 * peak_intensity + 0.15 * mean_intensity)
                * np.sqrt(max(original_area, 1.0))
                * max(fill_ratio, 0.15)
            )
            confidence = min(1.0, score / max(1.0, float(cfg.get("confidence_scale", 50.0))))
            detection = DetectionResult(
                True,
                point,
                confidence,
                "clahe_multi",
                {
                    "area": original_area,
                    "bbox": bbox,
                    "response_mode": response_debug["response_mode"],
                    "peak_response": peak_response,
                    "mean_response": float(response_mean / 255.0),
                    "peak_intensity": peak_intensity,
                    "mean_intensity": mean_intensity,
                    "fill_ratio": fill_ratio,
                    "aspect_ratio": aspect_ratio,
                    "threshold": float(threshold),
                    "score": score,
                    "peak_rank_in_component": rank,
                },
            )
            candidates.append((score, detection))

    if not candidates:
        return [
            DetectionResult(
                False,
                None,
                0.0,
                "clahe_multi",
                {
                    "threshold": threshold,
                    "response_mode": response_debug["response_mode"],
                    "min_response_peak": float(min_response_peak),
                    "min_peak_to_mean_ratio": float(min_peak_to_mean_ratio),
                },
                "no_light_detected",
            )
        ]
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [detection for _, detection in candidates[:max_candidates]]


def _component_peak_centers(
    gray_patch: np.ndarray,
    component_mask: np.ndarray,
    threshold: int,
    cfg: dict[str, Any],
) -> list[tuple[np.ndarray, float, float]]:
    max_peaks = max(1, int(cfg.get("max_peaks_per_component", 3)))
    peak_kernel = max(1, int(cfg.get("peak_kernel", 7)))
    if peak_kernel % 2 == 0:
        peak_kernel += 1
    min_peak_distance = max(1.0, float(cfg.get("min_peak_distance_px", 6.0)))
    peak_window_radius = max(1, int(cfg.get("peak_window_radius", 8)))
    peak_floor_ratio = min(max(float(cfg.get("peak_window_floor_ratio", 0.72)), 0.4), 1.0)

    component_pixels = gray_patch[component_mask]
    if component_pixels.size == 0:
        return []
    max_component_value = int(np.max(component_pixels))
    peak_relative_threshold = min(max(float(cfg.get("peak_relative_threshold", 0.88)), 0.5), 1.0)
    peak_threshold = max(threshold, int(round(max_component_value * peak_relative_threshold)))

    dilated = cv2.dilate(gray_patch, _rect_kernel(peak_kernel))
    local_max = component_mask & (gray_patch == dilated) & (gray_patch >= peak_threshold)
    ys, xs = np.nonzero(local_max)

    seeds: list[np.ndarray] = []
    if len(xs) > 0:
        values = gray_patch[ys, xs].astype(np.float64)
        order = np.argsort(values)[::-1]
        for idx in order:
            candidate = np.array([float(xs[idx]), float(ys[idx])], dtype=np.float64)
            if any(np.linalg.norm(candidate - existing) < min_peak_distance for existing in seeds):
                continue
            seeds.append(candidate)
            if len(seeds) >= max_peaks:
                break

    if not seeds:
        centroid = _component_weighted_centroid(component_mask, gray_patch)
        return [(centroid, float(max_component_value), float(np.count_nonzero(component_mask)))]

    peaks: list[tuple[np.ndarray, float, float]] = []
    for seed in seeds:
        sx = int(round(seed[0]))
        sy = int(round(seed[1]))
        x0 = max(0, sx - peak_window_radius)
        y0 = max(0, sy - peak_window_radius)
        x1 = min(gray_patch.shape[1], sx + peak_window_radius + 1)
        y1 = min(gray_patch.shape[0], sy + peak_window_radius + 1)
        local_component = component_mask[y0:y1, x0:x1]
        if not np.any(local_component):
            continue
        window = gray_patch[y0:y1, x0:x1]
        local_peak = float(np.max(window[local_component]))
        local_threshold = max(threshold, int(round(local_peak * peak_floor_ratio)))
        strong_mask = local_component & (window >= local_threshold)
        if not np.any(strong_mask):
            strong_mask = local_component
        local_center = _component_weighted_centroid(strong_mask, window)
        local_point = np.array([local_center[0] + x0, local_center[1] + y0], dtype=np.float64)
        local_area = float(np.count_nonzero(strong_mask))
        peaks.append((local_point, local_peak, local_area))

    if not peaks:
        centroid = _component_weighted_centroid(component_mask, gray_patch)
        return [(centroid, float(max_component_value), float(np.count_nonzero(component_mask)))]
    return peaks


def _detect_threshold(gray: np.ndarray, offset: tuple[int, int], method: str,
                      cfg: dict[str, Any], scale_back: float = 1.0) -> DetectionResult:
    threshold = int(cfg.get("threshold", 220))
    min_area = float(cfg.get("min_area", 2.0)) / (scale_back * scale_back)
    max_area = float(cfg.get("max_area", 1e9)) / (scale_back * scale_back)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(binary)
    candidates: list[tuple[float, np.ndarray, float]] = []
    for label in range(1, num_labels):
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        cx, cy = centroids[label]
        intensity = float(gray[int(round(cy)), int(round(cx))]) / 255.0
        candidates.append((area * intensity, np.array([cx, cy], dtype=np.float64), area))
    if not candidates:
        return DetectionResult(False, None, 0.0, method, {"threshold": threshold}, "no_blob_above_threshold")
    score, point, area = max(candidates, key=lambda item: item[0])
    global_point = _restore_point(point, offset, scale_back)
    confidence = min(1.0, score / max(1.0, float(cfg.get("confidence_scale", 30.0))))
    return DetectionResult(True, global_point, confidence, method, {"area": area * scale_back * scale_back, "threshold": threshold})


def _detect_max_response(gray: np.ndarray, offset: tuple[int, int], method: str,
                         cfg: dict[str, Any], scale_back: float = 1.0) -> DetectionResult:
    max_index = int(np.argmax(gray))
    y, x = np.unravel_index(max_index, gray.shape)
    radius = int(cfg.get("centroid_radius", 5))
    x0, y0 = max(0, x - radius), max(0, y - radius)
    x1, y1 = min(gray.shape[1], x + radius + 1), min(gray.shape[0], y + radius + 1)
    patch = gray[y0:y1, x0:x1].astype(np.float64)
    yy, xx = np.indices(patch.shape)
    weights = np.maximum(patch - float(cfg.get("local_background", 0)), 0.0)
    if np.sum(weights) <= 1e-6:
        point = np.array([x, y], dtype=np.float64)
    else:
        point = np.array(
            [
                float(np.sum((xx + x0) * weights) / np.sum(weights)),
                float(np.sum((yy + y0) * weights) / np.sum(weights)),
            ],
            dtype=np.float64,
        )
    global_point = _restore_point(point, offset, scale_back)
    return DetectionResult(True, global_point, float(gray[y, x] / 255.0), method, {"peak_value": int(gray[y, x])})


def _detect_blob(gray: np.ndarray, offset: tuple[int, int], method: str,
                 cfg: dict[str, Any], scale_back: float = 1.0) -> DetectionResult:
    params = cv2.SimpleBlobDetector_Params()
    params.filterByArea = True
    params.minArea = float(cfg.get("min_area", 2.0)) / (scale_back * scale_back)
    params.maxArea = float(cfg.get("max_area", 10000.0)) / (scale_back * scale_back)
    params.filterByColor = True
    params.blobColor = 255
    params.minThreshold = float(cfg.get("min_threshold", 150))
    params.maxThreshold = float(cfg.get("max_threshold", 255))
    params.thresholdStep = float(cfg.get("threshold_step", 5))
    params.filterByCircularity = bool(cfg.get("filter_by_circularity", False))
    if params.filterByCircularity:
        params.minCircularity = float(cfg.get("min_circularity", 0.4))
    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(gray)
    if not keypoints:
        return DetectionResult(False, None, 0.0, method, reason="no_blob_detected")
    keypoint = max(keypoints, key=lambda kp: kp.response if kp.response > 0 else kp.size)
    point = _restore_point(np.array([keypoint.pt[0], keypoint.pt[1]], dtype=np.float64), offset, scale_back)
    confidence = min(1.0, float((keypoint.response if keypoint.response > 0 else keypoint.size) / 20.0))
    return DetectionResult(True, point, confidence, method, {"size": float(keypoint.size)})


def draw_detections(image: np.ndarray, detections: list[DetectionResult], label: str) -> np.ndarray:
    canvas = image.copy()
    valid = [detection for detection in detections if detection.success and detection.point is not None]
    label_color = (0, 255, 0) if valid else (0, 0, 255)
    cv2.putText(canvas, label, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color, 2)

    if not detections:
        cv2.putText(canvas, "no detections", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return canvas

    for detection in detections:
        color = (0, 255, 0) if detection.success else (0, 0, 255)
        if detection.success and detection.point is not None:
            bbox = detection.debug.get("bbox")
            if bbox:
                x, y, w, h = [int(v) for v in bbox]
                cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
            face_bbox = detection.debug.get("face_bbox")
            if face_bbox:
                x, y, w, h = [int(v) for v in face_bbox]
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 255, 0), 2)
            for eye_box in detection.debug.get("eye_boxes", []):
                x, y, w, h = [int(v) for v in eye_box]
                cv2.rectangle(canvas, (x, y), (x + w, y + h), (255, 0, 255), 1)
            point = tuple(np.round(detection.point).astype(int))
            cv2.circle(canvas, point, 8, color, 2)
            cv2.putText(
                canvas,
                f"{detection.method} {detection.confidence:.2f}",
                (point[0] + 10, point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
        elif detection.reason:
            cv2.putText(canvas, detection.reason, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.putText(
        canvas,
        f"count={len(valid)}",
        (20, 60 if len(valid) == 0 else 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        label_color,
        2,
    )
    return canvas


def draw_detection(image: np.ndarray, detection: DetectionResult, label: str) -> np.ndarray:
    return draw_detections(image, [detection], label)
