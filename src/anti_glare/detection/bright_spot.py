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


def _clamp_ratio(value: Any, default: float, low: float = 0.0, high: float = 1.0) -> float:
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        ratio = default
    return min(high, max(low, ratio))


def _odd_kernel_size(value: int, minimum: int = 3) -> int:
    kernel_size = max(minimum, int(value))
    if kernel_size % 2 == 0:
        kernel_size += 1
    return kernel_size


def _resize_for_speed(image: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, float]:
    downscale = float(cfg.get("downscale", 1.0))
    if 0.0 < downscale < 1.0:
        resized = cv2.resize(image, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
        return resized, 1.0 / downscale
    return image, 1.0


def _crop_roi(image: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int], dict[str, Any]]:
    height, width = image.shape[:2]
    margin_ratio = _clamp_ratio(cfg.get("crop_margin_ratio", 0.05), 0.05, 0.0, 0.2)
    top_ratio = _clamp_ratio(cfg.get("crop_top_ratio", margin_ratio), margin_ratio, 0.0, 0.2)
    bottom_ratio = _clamp_ratio(cfg.get("crop_bottom_ratio", margin_ratio), margin_ratio, 0.0, 0.2)
    top_margin = int(round(height * top_ratio))
    bottom_margin = int(round(height * bottom_ratio))
    y0 = top_margin
    y1 = max(y0 + 1, height - bottom_margin)
    cropped = image[y0:y1, :]

    roi = cfg.get("roi")
    offset_x = 0
    offset_y = y0
    if roi:
        x, y, w, h = [int(v) for v in roi]
        x = max(0, x)
        y = max(0, y)
        w = max(1, w)
        h = max(1, h)
        cropped = cropped[y:y + h, x:x + w]
        offset_x += x
        offset_y += y

    meta = {
        "crop_top_px": int(y0),
        "crop_bottom_px": int(bottom_margin),
        "crop_height_px": int(cropped.shape[0]),
        "crop_width_px": int(cropped.shape[1]),
    }
    return cropped, (offset_x, offset_y), meta


def _to_gray(image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    if bool(cfg.get("clahe", True)):
        grid = max(1, int(cfg.get("clahe_grid_size", 8)))
        clip_limit = float(cfg.get("clahe_clip_limit", 2.0))
        gray = _clahe(clip_limit, grid, grid).apply(gray)
    blur = int(cfg.get("blur_ksize", 0))
    if blur > 1:
        blur = _odd_kernel_size(blur)
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    return gray


def _stage_copy(image: np.ndarray) -> np.ndarray:
    return image.copy()


def _restore_point(point: np.ndarray, offset: tuple[int, int], scale_back: float) -> np.ndarray:
    return point * scale_back + np.asarray(offset, dtype=np.float64)


def _build_sensitive_roi(shape: tuple[int, int], cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = shape
    horizon_ratio = _clamp_ratio(cfg.get("roi_horizon_ratio", 0.5), 0.5)
    top_expand_ratio = _clamp_ratio(cfg.get("roi_top_expand_ratio", 0.1), 0.1, 0.0, 0.5)
    left_ratio = _clamp_ratio(cfg.get("roi_left_ratio", 0.0), 0.0)
    right_ratio = _clamp_ratio(cfg.get("roi_right_ratio", 0.6), 0.6)

    horizon_y = int(round(height * horizon_ratio))
    roi_top = max(0, horizon_y - int(round(height * top_expand_ratio)))
    roi_bottom = height
    roi_left = int(round(width * left_ratio))
    roi_right = max(roi_left + 1, int(round(width * right_ratio)))
    roi_right = min(width, roi_right)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(mask, (roi_left, roi_top), (roi_right - 1, roi_bottom - 1), 255, thickness=-1)
    return mask, (roi_left, roi_top, roi_right - roi_left, roi_bottom - roi_top)


def _contour_patch_mask(contour: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    local_contour = contour.copy()
    local_contour[:, 0, 0] -= x
    local_contour[:, 0, 1] -= y
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [local_contour], -1, 255, thickness=-1)
    return mask.astype(bool)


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
    cropped, offset, crop_meta = _crop_roi(image, detector_cfg)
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
                **crop_meta,
            },
        }

    if gray.size == 0:
        detections = [DetectionResult(False, None, 0.0, method, reason="empty_roi")]
        return detections, debug_payload

    if method in {"clahe_multi", "multi_threshold", "lights"}:
        detections = _filter_min_confidence(
            _detect_clahe_multi(gray, offset, scale_back, detector_cfg, debug_payload=debug_payload),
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
        return detections, debug_payload
    if method in {"max_response", "brightest"}:
        detections = _filter_min_confidence(
            [_detect_max_response(gray, offset, method, detector_cfg, scale_back=scale_back)],
            detector_cfg,
        )
        return detections, debug_payload
    if method == "blob":
        detections = _filter_min_confidence(
            [_detect_blob(gray, offset, method, detector_cfg, scale_back=scale_back)],
            detector_cfg,
        )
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


def _detect_clahe_multi(
    gray: np.ndarray,
    offset: tuple[int, int],
    scale_back: float,
    cfg: dict[str, Any],
    debug_payload: dict[str, Any] | None = None,
) -> list[DetectionResult]:
    roi_mask, roi_rect = _build_sensitive_roi(gray.shape[:2], cfg)
    base_threshold = int(cfg.get("base_threshold", cfg.get("threshold", 240)))
    sensitive_threshold = int(cfg.get("sensitive_threshold", min(base_threshold, 210)))
    base_threshold = min(255, max(0, base_threshold))
    sensitive_threshold = min(255, max(0, sensitive_threshold))
    contrast_kernel = _odd_kernel_size(int(cfg.get("contrast_kernel", 33)), minimum=3)
    min_peak_delta = max(0.0, float(cfg.get("min_peak_delta", cfg.get("contrast_threshold", 6.0))))
    min_peak_to_mean_ratio = max(1.0, float(cfg.get("min_peak_to_mean_ratio", 1.05)))

    _, thresh_base = cv2.threshold(gray, base_threshold, 255, cv2.THRESH_BINARY)
    _, thresh_sensitive = cv2.threshold(gray, sensitive_threshold, 255, cv2.THRESH_BINARY)
    final_thresh = thresh_base.copy()
    final_thresh[roi_mask == 255] = thresh_sensitive[roi_mask == 255]

    background = cv2.GaussianBlur(gray, (contrast_kernel, contrast_kernel), 0)
    contrast_map = cv2.subtract(gray, background)
    if min_peak_delta > 0.0:
        _, contrast_binary = cv2.threshold(contrast_map, int(np.floor(min_peak_delta)), 255, cv2.THRESH_BINARY)
        final_thresh = cv2.bitwise_and(final_thresh, contrast_binary)
    else:
        contrast_binary = np.full_like(gray, 255)

    kernel_size = max(1, int(cfg.get("morph_kernel", 3)))
    iterations = max(1, int(cfg.get("morph_iterations", 1)))
    morph = final_thresh.copy()
    if kernel_size > 1:
        kernel = _rect_kernel(kernel_size)
        morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, kernel, iterations=iterations)

    if debug_payload is not None:
        debug_payload["stages"]["response"] = _stage_copy(contrast_map)
        debug_payload["stages"]["roi_mask"] = _stage_copy(roi_mask)
        debug_payload["stages"]["binary_threshold"] = _stage_copy(final_thresh)
        debug_payload["stages"]["binary_morph"] = _stage_copy(morph)
        debug_payload["meta"]["base_threshold"] = float(base_threshold)
        debug_payload["meta"]["sensitive_threshold"] = float(sensitive_threshold)
        debug_payload["meta"]["roi_rect"] = [int(v) for v in roi_rect]
        debug_payload["meta"]["response_mode"] = "clahe_roi_dual_threshold"
        debug_payload["meta"]["contrast_kernel"] = int(contrast_kernel)
        debug_payload["meta"]["min_peak_delta"] = float(min_peak_delta)
        debug_payload["meta"]["min_peak_to_mean_ratio"] = float(min_peak_to_mean_ratio)

    min_area = float(cfg.get("min_area", 5.0))
    max_area = float(cfg.get("max_area", 5000.0))
    min_aspect = float(cfg.get("min_aspect_ratio", 0.2))
    max_aspect = float(cfg.get("max_aspect_ratio", 6.0))
    min_fill_ratio = min(max(float(cfg.get("min_fill_ratio", 0.0)), 0.0), 1.0)
    max_candidates = max(1, int(cfg.get("max_candidates", 12)))
    confidence_scale = max(1.0, float(cfg.get("confidence_scale", 55.0)))

    contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[float, DetectionResult]] = []

    for contour in contours:
        area = float(cv2.contourArea(contour)) * scale_back * scale_back
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w <= 0 or h <= 0:
            continue

        aspect_ratio = float(w) / float(h)
        if aspect_ratio < min_aspect or aspect_ratio > max_aspect:
            continue

        mask_bool = _contour_patch_mask(contour, x, y, w, h)
        patch = gray[y:y + h, x:x + w]
        if patch.size == 0 or not np.any(mask_bool):
            continue

        fill_ratio = float(np.count_nonzero(mask_bool) / float(w * h))
        if fill_ratio < min_fill_ratio:
            continue

        values = patch[mask_bool]
        contrast_values = contrast_map[y:y + h, x:x + w][mask_bool]
        peak_intensity = float(np.max(values)) / 255.0
        mean_intensity = float(np.mean(values)) / 255.0
        peak_contrast = float(np.max(contrast_values))
        mean_contrast = float(np.mean(contrast_values))
        if peak_contrast < min_peak_delta:
            continue
        if peak_contrast / max(mean_contrast, 1e-6) < min_peak_to_mean_ratio:
            continue

        moments = cv2.moments(contour)
        if abs(moments["m00"]) <= 1e-9:
            continue

        center_x = float(moments["m10"] / moments["m00"])
        center_y = float(moments["m01"] / moments["m00"])
        point = _restore_point(np.array([center_x, center_y], dtype=np.float64), offset, scale_back)

        bbox = (
            int(round(x * scale_back + offset[0])),
            int(round(y * scale_back + offset[1])),
            int(round(w * scale_back)),
            int(round(h * scale_back)),
        )
        contour_points = np.round(contour.reshape(-1, 2) * scale_back + np.asarray(offset, dtype=np.float64)).astype(int)
        in_sensitive_roi = bool(roi_mask[min(max(int(round(center_y)), 0), roi_mask.shape[0] - 1), min(max(int(round(center_x)), 0), roi_mask.shape[1] - 1)] > 0)

        score = (
            peak_intensity * 18.0
            + mean_intensity * 8.0
            + min(18.0, peak_contrast * 0.9)
            + min(16.0, np.sqrt(max(area, 1.0)) * 1.2)
        )
        if in_sensitive_roi:
            score += 2.0
        confidence = min(1.0, score / confidence_scale)

        detection = DetectionResult(
            True,
            point,
            confidence,
            "clahe_multi",
            {
                "area": area,
                "bbox": bbox,
                "contour": contour_points.tolist(),
                "peak_intensity": peak_intensity,
                "mean_intensity": mean_intensity,
                "peak_contrast": peak_contrast / 255.0,
                "mean_contrast": mean_contrast / 255.0,
                "fill_ratio": fill_ratio,
                "aspect_ratio": aspect_ratio,
                "base_threshold": float(base_threshold),
                "sensitive_threshold": float(sensitive_threshold),
                "score": float(score),
                "center_mode": "contour_moment",
                "in_sensitive_roi": in_sensitive_roi,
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
                    "base_threshold": float(base_threshold),
                    "sensitive_threshold": float(sensitive_threshold),
                    "min_peak_delta": float(min_peak_delta),
                    "roi_rect": [int(v) for v in roi_rect],
                },
                "no_glare_region_detected",
            )
        ]

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [detection for _, detection in candidates[:max_candidates]]


def _detect_threshold(
    gray: np.ndarray,
    offset: tuple[int, int],
    method: str,
    cfg: dict[str, Any],
    scale_back: float = 1.0,
) -> DetectionResult:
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
    return DetectionResult(
        True,
        global_point,
        confidence,
        method,
        {"area": area * scale_back * scale_back, "threshold": threshold},
    )


def _detect_max_response(
    gray: np.ndarray,
    offset: tuple[int, int],
    method: str,
    cfg: dict[str, Any],
    scale_back: float = 1.0,
) -> DetectionResult:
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


def _detect_blob(
    gray: np.ndarray,
    offset: tuple[int, int],
    method: str,
    cfg: dict[str, Any],
    scale_back: float = 1.0,
) -> DetectionResult:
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
            contour_points = detection.debug.get("contour")
            if contour_points:
                contour = np.asarray(contour_points, dtype=np.int32).reshape(-1, 1, 2)
                cv2.drawContours(canvas, [contour], -1, (0, 255, 0), 2)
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
            center_color = (0, 0, 255) if contour_points else color
            cv2.circle(canvas, point, 6, center_color, -1)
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
