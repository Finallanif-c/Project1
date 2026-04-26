from __future__ import annotations

import threading
from typing import Any

import cv2
import numpy as np

from anti_glare.types import DetectionResult

_THRESHOLD_STATE_LOCK = threading.Lock()
_THRESHOLD_STATE: dict[tuple[Any, ...], dict[str, Any]] = {}

_LEGACY_METHOD_ALIASES = {
    "clahe_multi": "global_threshold",
    "multi_threshold": "global_threshold",
    "lights": "global_threshold",
    "glare": "global_threshold",
    "strong_glare": "global_threshold",
    "strong_light": "global_threshold",
    "threshold": "global_threshold",
    "max_response": "global_threshold",
    "brightest": "global_threshold",
    "blob": "global_threshold",
}


def _clamp_ratio(value: Any, default: float, low: float = 0.0, high: float = 1.0) -> float:
    try:
        ratio = float(value)
    except (TypeError, ValueError):
        ratio = default
    return min(high, max(low, ratio))


def _odd_kernel_size(value: Any, minimum: int = 3) -> int:
    try:
        kernel_size = int(value)
    except (TypeError, ValueError):
        kernel_size = minimum
    kernel_size = max(minimum, kernel_size)
    if kernel_size % 2 == 0:
        kernel_size += 1
    return kernel_size


def _stage_copy(image: np.ndarray) -> np.ndarray:
    return image.copy()


def _canonical_method(method: Any) -> str:
    name = str(method or "global_threshold").lower()
    return _LEGACY_METHOD_ALIASES.get(name, name)


def _crop_roi(image: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, tuple[int, int], dict[str, Any]]:
    height, width = image.shape[:2]
    margin_ratio = _clamp_ratio(cfg.get("crop_margin_ratio", 0.05), 0.05, 0.0, 0.25)
    top_margin = int(round(height * margin_ratio))
    bottom_margin = int(round(height * margin_ratio))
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
    median_blur = int(cfg.get("median_blur_ksize", 0))
    if median_blur > 1:
        median_blur = _odd_kernel_size(median_blur)
        gray = cv2.medianBlur(gray, median_blur)
    blur = int(cfg.get("blur_ksize", 0))
    if blur > 1:
        blur = _odd_kernel_size(blur)
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    return gray


def _resize_for_speed(image: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, float]:
    downscale = float(cfg.get("downscale", 0.25))
    if 0.0 < downscale < 1.0:
        resized = cv2.resize(image, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
        return resized, 1.0 / downscale
    return image, 1.0


def _restore_point(point: np.ndarray, offset: tuple[int, int], scale_back: float) -> np.ndarray:
    return point * scale_back + np.asarray(offset, dtype=np.float64)


def _hist_percentile(gray: np.ndarray, percentile: float) -> float:
    percentile = min(100.0, max(0.0, float(percentile)))
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).reshape(-1)
    target = max(1.0, float(gray.size) * percentile / 100.0)
    cumulative = np.cumsum(hist)
    index = int(np.searchsorted(cumulative, target, side="left"))
    return float(min(255, max(0, index)))


def _local_response(gray: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    kernel_size = _odd_kernel_size(cfg.get("local_background_ksize", 41), minimum=3)
    if kernel_size >= min(gray.shape[:2]) and min(gray.shape[:2]) > 3:
        kernel_size = _odd_kernel_size(max(3, min(gray.shape[:2]) - 2), minimum=3)
    background = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    response = cv2.subtract(gray, background)
    return response, background


def _state_key(gray_shape: tuple[int, int], cfg: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(cfg.get("state_key", "shared_light_stream")),
        int(gray_shape[0]),
        int(gray_shape[1]),
        float(cfg.get("downscale", 0.25)),
        float(cfg.get("threshold_k", 1.3)),
        float(cfg.get("expand_k", 0.6)),
        int(cfg.get("median_blur_ksize", 0)),
        float(cfg.get("seed_percentile", -1.0)),
        float(cfg.get("seed_percentile_margin", 2.0)),
        bool(cfg.get("use_local_contrast", False)),
        int(cfg.get("threshold_update_interval", 10)),
    )


def _thresholds_from_state(gray: np.ndarray, cfg: dict[str, Any]) -> dict[str, float]:
    key = _state_key(gray.shape[:2], cfg)
    update_interval = max(1, int(cfg.get("threshold_update_interval", 10)))
    threshold_k = float(cfg.get("threshold_k", 1.3))
    expand_k = float(cfg.get("expand_k", 0.6))
    threshold_min = float(cfg.get("threshold_min", 180.0))
    threshold_max = float(cfg.get("threshold_max", 255.0))
    expand_min = float(cfg.get("expand_min", 150.0))
    expand_max = float(cfg.get("expand_max", 245.0))
    seed_percentile = cfg.get("seed_percentile")
    seed_percentile_margin = float(cfg.get("seed_percentile_margin", 2.0))

    with _THRESHOLD_STATE_LOCK:
        state = _THRESHOLD_STATE.setdefault(key, {"frame_index": 0, "threshold": None, "expand_threshold": None})
        state["frame_index"] = int(state.get("frame_index", 0)) + 1
        recompute = (
            state.get("threshold") is None
            or state["frame_index"] == 1
            or (state["frame_index"] - 1) % update_interval == 0
        )
        if recompute:
            mean_arr, std_arr = cv2.meanStdDev(gray)
            mean_value = float(mean_arr[0][0])
            std_value = float(std_arr[0][0])
            std_sqrt = float(np.sqrt(max(std_value, 0.0)))
            adaptive_threshold = mean_value + threshold_k * std_sqrt
            percentile_value = None
            if seed_percentile is not None:
                percentile_value = _hist_percentile(gray, float(seed_percentile))
                adaptive_threshold = max(adaptive_threshold, percentile_value - seed_percentile_margin)
            threshold = np.clip(adaptive_threshold, threshold_min, min(threshold_max, 254.0))
            expand_threshold = np.clip(mean_value + expand_k * std_sqrt, expand_min, expand_max)
            if expand_threshold > threshold:
                expand_threshold = threshold
            state["mean"] = mean_value
            state["std"] = std_value
            state["std_sqrt"] = std_sqrt
            state["percentile_value"] = percentile_value
            state["threshold"] = float(threshold)
            state["expand_threshold"] = float(expand_threshold)

        return {
            "frame_index": float(state["frame_index"]),
            "update_interval": float(update_interval),
            "mean": float(state.get("mean", 0.0)),
            "std": float(state.get("std", 0.0)),
            "std_sqrt": float(state.get("std_sqrt", 0.0)),
            "threshold": float(state.get("threshold", 0.0)),
            "expand_threshold": float(state.get("expand_threshold", 0.0)),
            "threshold_k": float(threshold_k),
            "expand_k": float(expand_k),
            "percentile_value": float(state["percentile_value"]) if state.get("percentile_value") is not None else -1.0,
        }


def _local_contour_mask(contour: np.ndarray, width: int, height: int, x0: int, y0: int) -> np.ndarray:
    local = contour.copy()
    local[:, 0, 0] -= x0
    local[:, 0, 1] -= y0
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(mask, [local], -1, 255, thickness=-1)
    return mask


def _expand_contour(
    contour: np.ndarray,
    support_binary: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    x, y, w, h = cv2.boundingRect(contour)
    padding = max(1, int(cfg.get("expand_padding", 6)))
    x0 = max(0, x - padding)
    y0 = max(0, y - padding)
    x1 = min(support_binary.shape[1], x + w + padding)
    y1 = min(support_binary.shape[0], y + h + padding)

    low_mask = support_binary[y0:y1, x0:x1]
    seed_mask = _local_contour_mask(contour, x1 - x0, y1 - y0, x0, y0)

    connect_kernel = max(1, int(cfg.get("expand_connect_kernel", 3)))
    if connect_kernel > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (connect_kernel, connect_kernel))
        seed_overlap = cv2.dilate(seed_mask, kernel, iterations=1)
    else:
        seed_overlap = seed_mask

    num_labels, labels = cv2.connectedComponents(low_mask)
    target_labels = set(np.unique(labels[seed_overlap > 0]).tolist())
    target_labels.discard(0)
    if not target_labels:
        target_mask = seed_mask
    else:
        target_mask = np.isin(labels, list(target_labels)).astype(np.uint8) * 255

    contours, _ = cv2.findContours(target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return contour, seed_mask

    expanded = max(contours, key=cv2.contourArea)
    expanded[:, 0, 0] += x0
    expanded[:, 0, 1] += y0
    return expanded, target_mask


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
            "global_threshold",
            debug={"min_confidence": min_confidence},
            reason="low_confidence",
        )
    ]


def _detect_global_threshold(
    gray: np.ndarray,
    offset: tuple[int, int],
    scale_back: float,
    cfg: dict[str, Any],
    debug_payload: dict[str, Any] | None = None,
) -> list[DetectionResult]:
    thresholds = _thresholds_from_state(gray, cfg)
    high_threshold = thresholds["threshold"]
    low_threshold = thresholds["expand_threshold"]
    use_local_contrast = bool(cfg.get("use_local_contrast", False))
    min_seed_contrast = max(0.0, float(cfg.get("min_local_contrast", 8.0)))
    min_expand_contrast = max(0.0, float(cfg.get("min_expand_local_contrast", 2.0)))

    _, intensity_seed = cv2.threshold(gray, int(round(high_threshold)), 255, cv2.THRESH_BINARY)
    _, intensity_expand = cv2.threshold(gray, int(round(low_threshold)), 255, cv2.THRESH_BINARY)
    if use_local_contrast:
        response, background = _local_response(gray, cfg)
        _, contrast_seed = cv2.threshold(response, int(round(min_seed_contrast)), 255, cv2.THRESH_BINARY)
        _, contrast_expand = cv2.threshold(response, int(round(min_expand_contrast)), 255, cv2.THRESH_BINARY)
        seed_binary = cv2.bitwise_and(intensity_seed, contrast_seed)
        expand_binary = cv2.bitwise_and(intensity_expand, contrast_expand)
    else:
        response = np.zeros_like(gray)
        background = np.zeros_like(gray)
        contrast_seed = np.full_like(gray, 255)
        seed_binary = intensity_seed
        expand_binary = intensity_expand

    open_kernel_size = max(0, int(cfg.get("seed_open_kernel", 0)))
    if open_kernel_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd_kernel_size(open_kernel_size),) * 2)
        seed_binary = cv2.morphologyEx(seed_binary, cv2.MORPH_OPEN, kernel)
    close_kernel_size = max(0, int(cfg.get("seed_close_kernel", 3)))
    if close_kernel_size > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd_kernel_size(close_kernel_size),) * 2)
        seed_binary = cv2.morphologyEx(seed_binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(seed_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    final_mask = np.zeros_like(seed_binary)
    min_area = max(0.0, float(cfg.get("min_area", 5.0)))
    max_area = max(min_area, float(cfg.get("max_area", 5000.0)))
    max_candidates = max(1, int(cfg.get("max_candidates", 6)))
    confidence_scale = max(1.0, float(cfg.get("confidence_scale", 48.0)))

    candidates: list[tuple[float, DetectionResult]] = []
    for contour in contours:
        expanded_contour, _expanded_mask = _expand_contour(contour, expand_binary, cfg)
        expanded_area = float(cv2.contourArea(expanded_contour)) * scale_back * scale_back
        if expanded_area < min_area or expanded_area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(expanded_contour)
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(gray.shape[1], x + w)
        y1 = min(gray.shape[0], y + h)
        patch = gray[y0:y1, x0:x1]
        local_mask = _local_contour_mask(expanded_contour, x1 - x0, y1 - y0, x0, y0).astype(bool)
        if patch.size == 0 or not np.any(local_mask):
            continue

        values = patch[local_mask]
        response_values = response[y0:y1, x0:x1][local_mask]
        peak_contrast = float(np.max(response_values)) if response_values.size else 0.0
        mean_contrast = float(np.mean(response_values)) if response_values.size else 0.0
        if use_local_contrast and peak_contrast < min_seed_contrast:
            continue

        yy, xx = np.indices(patch.shape, dtype=np.float64)
        weights = np.zeros_like(patch, dtype=np.float64)
        intensity_weight = np.maximum(patch[local_mask].astype(np.float64) - low_threshold, 1.0)
        if use_local_contrast:
            contrast_weight = np.maximum(response_values.astype(np.float64), 1.0)
            weights[local_mask] = intensity_weight * contrast_weight
        else:
            weights[local_mask] = intensity_weight
        weight_sum = float(np.sum(weights))
        if weight_sum <= 1e-9:
            moments = cv2.moments(expanded_contour)
            if abs(moments["m00"]) <= 1e-9:
                continue
            center_x = float(moments["m10"] / moments["m00"])
            center_y = float(moments["m01"] / moments["m00"])
        else:
            center_x = float(np.sum((xx + x0) * weights) / weight_sum)
            center_y = float(np.sum((yy + y0) * weights) / weight_sum)

        point = _restore_point(np.array([center_x, center_y], dtype=np.float64), offset, scale_back)
        peak_intensity = float(np.max(values)) / 255.0
        mean_intensity = float(np.mean(values)) / 255.0
        contrast_score = min(22.0, peak_contrast * 0.9) + min(10.0, mean_contrast * 0.7) if use_local_contrast else 0.0
        score = (
            peak_intensity * 26.0
            + mean_intensity * 12.0
            + contrast_score
            + min(16.0, np.sqrt(max(expanded_area, 1.0)) * 0.75)
        )
        confidence = min(1.0, score / confidence_scale)

        contour_points = np.round(
            expanded_contour.reshape(-1, 2) * scale_back + np.asarray(offset, dtype=np.float64)
        ).astype(int)
        bbox = (
            int(round(x * scale_back + offset[0])),
            int(round(y * scale_back + offset[1])),
            int(round(w * scale_back)),
            int(round(h * scale_back)),
        )
        cv2.drawContours(final_mask, [expanded_contour], -1, 255, thickness=-1)
        detection = DetectionResult(
            True,
            point,
            confidence,
            "global_threshold",
            {
                "area": expanded_area,
                "bbox": bbox,
                "contour": contour_points.tolist(),
                "high_threshold": high_threshold,
                "low_threshold": low_threshold,
                "mean_intensity": mean_intensity,
                "peak_intensity": peak_intensity,
                "mean_local_contrast": mean_contrast / 255.0,
                "peak_local_contrast": peak_contrast / 255.0,
                "score": score,
                "frame_index": int(thresholds["frame_index"]),
            },
        )
        candidates.append((score, detection))

    if debug_payload is not None:
        if use_local_contrast:
            debug_payload["stages"]["local_background"] = _stage_copy(background)
            debug_payload["stages"]["local_response"] = _stage_copy(response)
            debug_payload["stages"]["binary_contrast"] = _stage_copy(contrast_seed)
        debug_payload["stages"]["binary_intensity_seed"] = _stage_copy(intensity_seed)
        debug_payload["stages"]["binary_seed"] = _stage_copy(seed_binary)
        debug_payload["stages"]["binary_expand"] = _stage_copy(expand_binary)
        debug_payload["stages"]["binary_final"] = _stage_copy(final_mask)
        debug_payload["meta"].update(
            {
                "threshold": float(high_threshold),
                "expand_threshold": float(low_threshold),
                "threshold_mean": float(thresholds["mean"]),
                "threshold_std": float(thresholds["std"]),
                "threshold_std_sqrt": float(thresholds["std_sqrt"]),
                "threshold_k": float(thresholds["threshold_k"]),
                "expand_k": float(thresholds["expand_k"]),
                "seed_percentile_value": float(thresholds["percentile_value"]),
                "use_local_contrast": bool(use_local_contrast),
                "min_local_contrast": float(min_seed_contrast),
                "min_expand_local_contrast": float(min_expand_contrast),
                "frame_index": int(thresholds["frame_index"]),
                "threshold_update_interval": int(thresholds["update_interval"]),
                "response_mode": "local_contrast_glare_detector" if use_local_contrast else "global_threshold_expand_contour",
            }
        )

    if not candidates:
        return [
            DetectionResult(
                False,
                None,
                0.0,
                "global_threshold",
                debug={
                    "high_threshold": float(high_threshold),
                    "low_threshold": float(low_threshold),
                    "min_local_contrast": float(min_seed_contrast),
                    "frame_index": int(thresholds["frame_index"]),
                },
                reason="no_contour_after_area_filter",
            )
        ]

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [detection for _, detection in candidates[:max_candidates]]


def _detect_bright_spots_impl(
    image: np.ndarray,
    detector_cfg: dict[str, Any],
    return_debug: bool = False,
) -> tuple[list[DetectionResult], dict[str, Any] | None]:
    method = _canonical_method(detector_cfg.get("method", "global_threshold"))
    if method != "global_threshold":
        raise ValueError(f"Unsupported bright spot detection method: {method}")

    cropped, offset, crop_meta = _crop_roi(image, detector_cfg)
    gray = _to_gray(cropped, detector_cfg)
    resized, scale_back = _resize_for_speed(gray, detector_cfg)

    debug_payload: dict[str, Any] | None = None
    if return_debug:
        debug_payload = {
            "method": method,
            "stages": {
                "input": _stage_copy(resized),
                "gray": _stage_copy(resized),
            },
            "meta": {
                "roi_offset": [int(offset[0]), int(offset[1])],
                "scale_back": float(scale_back),
                **crop_meta,
            },
        }

    if resized.size == 0:
        detections = [DetectionResult(False, None, 0.0, method, reason="empty_roi")]
        return detections, debug_payload

    detections = _filter_min_confidence(
        _detect_global_threshold(resized, offset, scale_back, detector_cfg, debug_payload=debug_payload),
        detector_cfg,
    )
    return detections, debug_payload


def detect_bright_spots(image: np.ndarray, detector_cfg: dict[str, Any]) -> list[DetectionResult]:
    detections, _ = _detect_bright_spots_impl(image, detector_cfg, return_debug=False)
    return detections


def detect_bright_spots_debug(image: np.ndarray, detector_cfg: dict[str, Any]) -> tuple[list[DetectionResult], dict[str, Any]]:
    detections, debug_payload = _detect_bright_spots_impl(image, detector_cfg, return_debug=True)
    if debug_payload is None:
        debug_payload = {"method": "global_threshold", "stages": {}, "meta": {}}
    return detections, debug_payload


def detect_bright_spot(image: np.ndarray, detector_cfg: dict[str, Any]) -> DetectionResult:
    detections = detect_bright_spots(image, detector_cfg)
    successes = [detection for detection in detections if detection.success and detection.point is not None]
    if successes:
        return max(successes, key=lambda detection: detection.confidence)
    return detections[0] if detections else DetectionResult(False, None, 0.0, "global_threshold", reason="no_detection")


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
            for eye_key, eye_label, eye_color in (
                ("left_eye_point", "L", (255, 0, 255)),
                ("right_eye_point", "R", (0, 255, 255)),
            ):
                eye_point_value = detection.debug.get(eye_key)
                if isinstance(eye_point_value, (list, tuple, np.ndarray)) and len(eye_point_value) == 2:
                    eye_point = tuple(np.round(np.asarray(eye_point_value, dtype=np.float64)).astype(int))
                    cv2.circle(canvas, eye_point, 5, eye_color, -1)
                    cv2.putText(
                        canvas,
                        eye_label,
                        (eye_point[0] + 7, eye_point[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        eye_color,
                        1,
                    )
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
