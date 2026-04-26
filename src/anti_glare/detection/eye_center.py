from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.types import DetectionResult

_THREAD_LOCAL = threading.local()
EYE_POINT_KEYS = ("left_eye_point", "right_eye_point")


def _thread_cache(name: str) -> dict[tuple[Any, ...], Any]:
    cache = getattr(_THREAD_LOCAL, name, None)
    if cache is None:
        cache = {}
        setattr(_THREAD_LOCAL, name, cache)
    return cache


def _point_from_debug(value: Any) -> np.ndarray | None:
    if not isinstance(value, (list, tuple, np.ndarray)):
        return None
    point = np.asarray(value, dtype=np.float64).reshape(-1)
    if point.shape[0] != 2 or not np.all(np.isfinite(point)):
        return None
    return point


def eye_points_from_detection(detection: DetectionResult) -> dict[str, np.ndarray]:
    points: dict[str, np.ndarray] = {}
    for key in EYE_POINT_KEYS:
        point = _point_from_debug(detection.debug.get(key))
        if point is not None:
            points[key] = point
    return points


def eye_points_array_from_detection(detection: DetectionResult) -> np.ndarray:
    points = eye_points_from_detection(detection)
    return np.asarray(
        [points.get(key, np.full(2, np.nan, dtype=np.float64)) for key in EYE_POINT_KEYS],
        dtype=np.float64,
    )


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


def _prepare_gray(image: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    if bool(cfg.get("clahe", True)):
        grid = max(1, int(cfg.get("clahe_grid_size", 8)))
        gray = _clahe(float(cfg.get("clahe_clip_limit", 2.0)), grid, grid).apply(gray)
    blur = int(cfg.get("blur_ksize", 5))
    if blur > 1:
        if blur % 2 == 0:
            blur += 1
        gray = cv2.GaussianBlur(gray, (blur, blur), 0)
    return gray


def _load_cascade(filename: str) -> cv2.CascadeClassifier:
    cache = _thread_cache("cascade_cache")
    key = (str(filename),)
    cascade = cache.get(key)
    if cascade is None:
        cascade = cv2.CascadeClassifier(str(cv2.data.haarcascades + filename))
        cache[key] = cascade
    return cascade


def _clip_region(region: tuple[int, int, int, int], image_shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    x, y, w, h = [int(v) for v in region]
    height, width = image_shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(width, x + max(0, w))
    y1 = min(height, y + max(0, h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def _cascade_detections(gray: np.ndarray, cascade_name: str, scale_factor: float,
                        min_neighbors: int, min_size: tuple[int, int]) -> np.ndarray:
    cascade = _load_cascade(cascade_name)
    if cascade.empty():
        return np.empty((0, 4), dtype=np.int32)
    return cascade.detectMultiScale(
        gray,
        scaleFactor=max(1.01, scale_factor),
        minNeighbors=max(1, min_neighbors),
        minSize=min_size,
    )


def _choose_face(faces: np.ndarray, image_shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    if len(faces) == 0:
        return None
    height, width = image_shape
    image_center = np.array([width * 0.5, height * 0.45], dtype=np.float64)

    def score(face: np.ndarray) -> float:
        x, y, w, h = [int(v) for v in face]
        center = np.array([x + 0.5 * w, y + 0.45 * h], dtype=np.float64)
        distance = float(np.linalg.norm(center - image_center))
        return float(w * h) - 0.35 * distance * distance

    best = max(faces, key=score)
    return tuple(int(v) for v in best)


def _detect_face_bbox(gray: np.ndarray, cfg: dict[str, Any]) -> tuple[int, int, int, int] | None:
    face_cfg = cfg.get("face", {})
    downscale = float(face_cfg.get("downscale", 0.5))
    if 0.0 < downscale < 1.0:
        resized = cv2.resize(gray, None, fx=downscale, fy=downscale, interpolation=cv2.INTER_AREA)
        scale_back = 1.0 / downscale
    else:
        resized = gray
        scale_back = 1.0
    min_size = max(24, int(face_cfg.get("min_size", 60)))
    faces = _cascade_detections(
        resized,
        str(face_cfg.get("cascade", "haarcascade_frontalface_default.xml")),
        float(face_cfg.get("scale_factor", 1.08)),
        int(face_cfg.get("min_neighbors", 4)),
        (max(12, int(min_size * (1.0 / scale_back))), max(12, int(min_size * (1.0 / scale_back)))),
    )
    chosen = _choose_face(faces, resized.shape[:2])
    if chosen is None:
        return None
    x, y, w, h = chosen
    return (
        int(round(x * scale_back)),
        int(round(y * scale_back)),
        int(round(w * scale_back)),
        int(round(h * scale_back)),
    )


def _resolve_model_path(path_value: Any) -> Path:
    path = Path(str(path_value))
    return path if path.is_absolute() else (Path.cwd() / path)


def _yunet_model_path(cfg: dict[str, Any]) -> Path:
    return _resolve_model_path(
        cfg.get("yunet_model_path", cfg.get("model_path", "models/face_detection_yunet_2023mar.onnx"))
    )


def _load_yunet_detector(image_size: tuple[int, int], cfg: dict[str, Any]) -> tuple[Any | None, str | None]:
    create_fn = getattr(cv2, "FaceDetectorYN_create", None)
    if create_fn is None:
        face_detector_cls = getattr(cv2, "FaceDetectorYN", None)
        create_fn = getattr(face_detector_cls, "create", None) if face_detector_cls is not None else None
    if create_fn is None:
        return None, "opencv_yunet_api_unavailable"

    model_path = _yunet_model_path(cfg)
    if not model_path.exists():
        return None, f"yunet_model_missing:{model_path}"

    score_threshold = float(cfg.get("yunet_score_threshold", cfg.get("score_threshold", 0.60)))
    nms_threshold = float(cfg.get("yunet_nms_threshold", cfg.get("nms_threshold", 0.30)))
    top_k = int(cfg.get("yunet_top_k", cfg.get("top_k", 5000)))
    backend_id = int(cfg.get("yunet_backend_id", cfg.get("backend_id", 0)))
    target_id = int(cfg.get("yunet_target_id", cfg.get("target_id", 0)))

    cache = _thread_cache("yunet_detector_cache")
    key = (str(model_path), score_threshold, nms_threshold, top_k, backend_id, target_id)
    detector = cache.get(key)
    if detector is None:
        width, height = image_size
        try:
            detector = create_fn(
                str(model_path),
                "",
                (width, height),
                score_threshold,
                nms_threshold,
                top_k,
                backend_id,
                target_id,
            )
        except TypeError:
            detector = create_fn(str(model_path), "", (width, height), score_threshold, nms_threshold, top_k)
        cache[key] = detector
    detector.setInputSize(tuple(int(v) for v in image_size))
    return detector, None


def _detect_yunet_faces(image: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, str | None]:
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    height, width = bgr.shape[:2]
    if width <= 0 or height <= 0:
        return np.empty((0, 15), dtype=np.float32), "empty_roi"

    detector, reason = _load_yunet_detector((width, height), cfg)
    if detector is None:
        return np.empty((0, 15), dtype=np.float32), reason

    try:
        _, faces = detector.detect(bgr)
    except cv2.error as exc:
        return np.empty((0, 15), dtype=np.float32), f"yunet_detect_error:{exc}"

    if faces is None or len(faces) == 0:
        return np.empty((0, 15), dtype=np.float32), "no_yunet_face"
    return np.asarray(faces, dtype=np.float64), None


def _choose_yunet_face(faces: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray | None:
    if len(faces) == 0:
        return None
    height, width = image_shape
    image_center = np.array([width * 0.5, height * 0.45], dtype=np.float64)

    def score(row: np.ndarray) -> float:
        x, y, w, h = [float(v) for v in row[:4]]
        face_score = float(row[14]) if len(row) > 14 else 1.0
        center = np.array([x + 0.5 * w, y + 0.45 * h], dtype=np.float64)
        distance = float(np.linalg.norm(center - image_center))
        return face_score * max(1.0, w * h) - 0.35 * distance * distance

    return max(faces, key=score)


def _detect_yunet_eyes(image: np.ndarray, cfg: dict[str, Any]) -> DetectionResult | None:
    faces, reason = _detect_yunet_faces(image, cfg)
    if len(faces) == 0:
        return None
    row = _choose_yunet_face(faces, image.shape[:2])
    if row is None or len(row) < 8:
        return None

    x, y, w, h = [float(v) for v in row[:4]]
    raw_eye_a = np.asarray(row[4:6], dtype=np.float64)
    raw_eye_b = np.asarray(row[6:8], dtype=np.float64)
    if not np.all(np.isfinite(raw_eye_a)) or not np.all(np.isfinite(raw_eye_b)):
        return None

    eyes = sorted([raw_eye_a, raw_eye_b], key=lambda point: float(point[0]))
    left_eye = np.asarray(eyes[0], dtype=np.float64)
    right_eye = np.asarray(eyes[1], dtype=np.float64)
    point = 0.5 * (left_eye + right_eye)
    confidence = float(row[14]) if len(row) > 14 else 0.75
    confidence = min(1.0, max(0.0, confidence))
    landmarks = np.asarray(row[4:14], dtype=np.float64).reshape(-1, 2) if len(row) >= 14 else np.vstack([left_eye, right_eye])
    return DetectionResult(
        True,
        point,
        confidence,
        "yunet_eyes",
        {
            "face_bbox": (int(round(x)), int(round(y)), int(round(w)), int(round(h))),
            "left_eye_point": left_eye.tolist(),
            "right_eye_point": right_eye.tolist(),
            "direct_point": point.tolist(),
            "landmarks": landmarks.tolist(),
            "yunet_score": confidence,
            "selected_source": "yunet_eyes",
        },
        reason,
    )


def _darkest_point(gray: np.ndarray, region: tuple[int, int, int, int]) -> np.ndarray | None:
    x, y, w, h = region
    if w <= 2 or h <= 2:
        return None
    patch = gray[y:y + h, x:x + w].astype(np.float64)
    if patch.size == 0:
        return None
    inverted = 255.0 - patch
    yy, xx = np.indices(patch.shape, dtype=np.float64)
    total = float(np.sum(inverted))
    if total <= 1e-9:
        return np.array([x + 0.5 * w, y + 0.5 * h], dtype=np.float64)
    return np.array(
        [
            x + float(np.sum(xx * inverted) / total),
            y + float(np.sum(yy * inverted) / total),
        ],
        dtype=np.float64,
    )


def _odd_ksize(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def _eye_band(face_bbox: tuple[int, int, int, int], cfg: dict[str, Any],
              image_shape: tuple[int, int]) -> tuple[int, int, int, int] | None:
    x, y, w, h = face_bbox
    top_ratio = float(cfg.get("eye_band_top_ratio", 0.24))
    bottom_ratio = float(cfg.get("eye_band_bottom_ratio", 0.64))
    side_margin_ratio = float(cfg.get("eye_side_margin_ratio", 0.08))
    top_ratio = min(max(top_ratio, 0.0), 0.85)
    bottom_ratio = min(max(bottom_ratio, top_ratio + 0.1), 1.0)
    side_margin_ratio = min(max(side_margin_ratio, 0.0), 0.4)
    left = int(round(x + side_margin_ratio * w))
    right = int(round(x + (1.0 - side_margin_ratio) * w))
    top = int(round(y + top_ratio * h))
    bottom = int(round(y + bottom_ratio * h))
    return _clip_region((left, top, right - left, bottom - top), image_shape)


def _split_eye_regions(face_bbox: tuple[int, int, int, int], cfg: dict[str, Any],
                       image_shape: tuple[int, int]) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None:
    band = _eye_band(face_bbox, cfg, image_shape)
    if band is None:
        return None
    bx, by, bw, bh = band
    inner_gap_ratio = min(max(float(cfg.get("eye_inner_gap_ratio", 0.12)), 0.0), 0.4)
    gap = int(round(inner_gap_ratio * bw))
    half_gap = gap // 2
    center_x = bx + bw // 2
    left_region = _clip_region((bx, by, center_x - half_gap - bx, bh), image_shape)
    right_region = _clip_region((center_x + half_gap, by, bx + bw - (center_x + half_gap), bh), image_shape)
    if left_region is None or right_region is None:
        return None
    return left_region, right_region


def _region_weighted_center(score_map: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    if not np.any(mask):
        return None
    yy, xx = np.indices(score_map.shape, dtype=np.float64)
    weights = score_map.astype(np.float64) * mask.astype(np.float64)
    total = float(np.sum(weights))
    if total <= 1e-9:
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return None
        return np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64)
    return np.array(
        [
            float(np.sum(xx * weights) / total),
            float(np.sum(yy * weights) / total),
        ],
        dtype=np.float64,
    )


def _region_dark_eye_point(gray: np.ndarray, region: tuple[int, int, int, int], cfg: dict[str, Any]) -> tuple[np.ndarray, float] | None:
    x, y, w, h = region
    if w < 4 or h < 4:
        return None
    patch = gray[y:y + h, x:x + w].astype(np.float32)
    if patch.size == 0:
        return None
    patch = cv2.GaussianBlur(patch, (_odd_ksize(cfg.get("eye_local_blur_ksize", 3)),) * 2, 0)
    darkness = (255.0 - patch) / 255.0
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    gradient /= float(np.max(gradient) + 1e-6)
    dark_weight = float(cfg.get("eye_dark_weight", 0.78))
    gradient_weight = float(cfg.get("eye_gradient_weight", 0.22))
    raw_score = dark_weight * darkness + gradient_weight * gradient

    yy = np.linspace(0.0, 1.0, h, dtype=np.float32).reshape(-1, 1)
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32).reshape(1, -1)
    expected_y = min(max(float(cfg.get("eye_expected_vertical_ratio", 0.56)), 0.1), 0.9)
    y_sigma = max(0.08, float(cfg.get("eye_vertical_sigma", 0.22)))
    x_sigma = max(0.08, float(cfg.get("eye_horizontal_sigma", 0.34)))
    prior = np.exp(-0.5 * (((yy - expected_y) / y_sigma) ** 2 + ((xx - 0.5) / x_sigma) ** 2)).astype(np.float32)
    score = raw_score * prior

    percentile = min(max(float(cfg.get("eye_score_percentile", 86.0)), 55.0), 99.5)
    threshold = float(np.percentile(score, percentile))
    mask = (score >= threshold).astype(np.uint8)
    kernel_size = _odd_ksize(cfg.get("eye_region_kernel", 3))
    if kernel_size > 1:
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if not np.any(mask):
        return None

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_label = 0
    best_score = -1.0
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        component_mask = labels == label
        component_score = float(np.sum(score[component_mask]))
        if component_score > best_score:
            best_score = component_score
            best_label = label
    if best_label <= 0:
        return None

    component_mask = labels == best_label
    local_center = _region_weighted_center(score, component_mask)
    if local_center is None:
        return None
    point = np.array([local_center[0] + x, local_center[1] + y], dtype=np.float64)
    area = float(stats[best_label, cv2.CC_STAT_AREA]) / max(1.0, float(w * h))
    peak_score = float(np.max(score[component_mask]))
    confidence = min(1.0, 0.35 + 0.45 * peak_score + 0.2 * min(1.0, area / 0.2))
    return point, confidence


def _eye_region_from_corners(
    corners: np.ndarray,
    image_shape: tuple[int, int],
    cfg: dict[str, Any],
) -> tuple[int, int, int, int] | None:
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if corners.shape[0] < 2:
        return None
    x_min = float(np.min(corners[:, 0]))
    x_max = float(np.max(corners[:, 0]))
    center = np.mean(corners, axis=0)
    eye_width = max(4.0, float(x_max - x_min))
    horizontal_pad = max(0.05, float(cfg.get("pupil_horizontal_pad_ratio", 0.38)))
    upper_ratio = max(0.2, float(cfg.get("pupil_upper_pad_ratio", 0.7)))
    lower_ratio = max(0.2, float(cfg.get("pupil_lower_pad_ratio", 0.55)))
    eye_height = max(6.0, eye_width * float(cfg.get("pupil_region_height_ratio", 0.82)))

    left = int(round(x_min - horizontal_pad * eye_width))
    right = int(round(x_max + horizontal_pad * eye_width))
    top = int(round(center[1] - upper_ratio * eye_height))
    bottom = int(round(center[1] + lower_ratio * eye_height))
    return _clip_region((left, top, right - left, bottom - top), image_shape)


def _refine_pupil_from_corners(
    gray: np.ndarray,
    corners: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, float, tuple[int, int, int, int] | None, np.ndarray, np.ndarray] | None:
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    if corners.shape[0] < 2:
        return None
    coarse_point = np.mean(corners, axis=0)
    region = _eye_region_from_corners(corners, gray.shape[:2], cfg)
    if region is None:
        return coarse_point, 0.35, None, coarse_point, coarse_point

    refined = _region_dark_eye_point(gray, region, cfg)
    if refined is None:
        return coarse_point, 0.42, region, coarse_point, coarse_point

    refined_point, refined_confidence = refined
    eye_width = max(4.0, float(np.max(corners[:, 0]) - np.min(corners[:, 0])))
    max_shift = max(3.0, eye_width * float(cfg.get("pupil_max_shift_ratio", 0.45)))
    delta = refined_point - coarse_point
    delta_norm = float(np.linalg.norm(delta))
    if delta_norm > max_shift and delta_norm > 1e-9:
        refined_point = coarse_point + delta / delta_norm * max_shift

    refine_alpha = min(max(float(cfg.get("pupil_refine_alpha", 0.82)), 0.0), 1.0)
    point = coarse_point * (1.0 - refine_alpha) + refined_point * refine_alpha
    confidence = min(0.96, 0.3 + 0.7 * refined_confidence)
    return point, confidence, region, coarse_point, refined_point


def _estimate_eye_from_face(gray: np.ndarray, face_bbox: tuple[int, int, int, int], cfg: dict[str, Any]) -> DetectionResult:
    regions = _split_eye_regions(face_bbox, cfg, gray.shape[:2])
    if regions is None:
        x, y, w, h = face_bbox
        fallback = np.array([x + 0.5 * w, y + 0.46 * h], dtype=np.float64)
        return DetectionResult(
            True,
            fallback,
            0.35,
            "face_assisted",
            {"face_bbox": face_bbox, "face_point": fallback.tolist()},
            "invalid_eye_regions",
        )
    left_region, right_region = regions
    left_eye = _region_dark_eye_point(gray, left_region, cfg)
    right_eye = _region_dark_eye_point(gray, right_region, cfg)
    candidates = [item for item in (left_eye, right_eye) if item is not None]
    if len(candidates) == 2:
        point = 0.5 * (candidates[0][0] + candidates[1][0])
        confidence = min(0.95, 0.2 + 0.5 * (candidates[0][1] + candidates[1][1]))
        reason = None
    elif len(candidates) == 1:
        point = candidates[0][0]
        confidence = min(0.8, 0.25 + 0.65 * candidates[0][1])
        reason = "single_eye_region"
    else:
        x, y, w, h = face_bbox
        point = np.array([x + 0.5 * w, y + 0.46 * h], dtype=np.float64)
        confidence = 0.35
        reason = "dark_eye_region_not_found"
    debug: dict[str, Any] = {
        "face_bbox": face_bbox,
        "face_point": point.tolist(),
        "eye_regions": [left_region, right_region],
    }
    if left_eye is not None:
        debug["left_eye_point"] = left_eye[0].tolist()
    if right_eye is not None:
        debug["right_eye_point"] = right_eye[0].tolist()
    return DetectionResult(True, point, confidence, "face_assisted", debug, reason)


def _detect_eyes_with_cascade(gray: np.ndarray, face_bbox: tuple[int, int, int, int] | None,
                              cfg: dict[str, Any]) -> DetectionResult | None:
    eye_cfg = cfg.get("eye_cascade", {})
    if face_bbox is not None:
        band = _eye_band(face_bbox, cfg, gray.shape[:2])
        if band is None:
            return None
        x, y, w, h = band
        roi = gray[y:y + h, x:x + w]
        roi_offset = np.array([x, y], dtype=np.float64)
    else:
        h_img, w_img = gray.shape[:2]
        roi = gray[:max(8, int(0.72 * h_img)), :]
        roi_offset = np.array([0.0, 0.0], dtype=np.float64)
        w = roi.shape[1]
        h = roi.shape[0]

    if roi.size == 0:
        return None

    detections = _cascade_detections(
        roi,
        str(eye_cfg.get("cascade", "haarcascade_eye_tree_eyeglasses.xml")),
        float(eye_cfg.get("scale_factor", 1.05)),
        int(eye_cfg.get("min_neighbors", 3)),
        (max(8, int(eye_cfg.get("min_width", 16))), max(8, int(eye_cfg.get("min_height", 10)))),
    )
    if len(detections) == 0:
        return None

    min_aspect = float(eye_cfg.get("min_aspect_ratio", 0.4))
    max_aspect = float(eye_cfg.get("max_aspect_ratio", 3.2))
    filtered_boxes: list[tuple[int, int, int, int]] = []
    for det in detections:
        ex, ey, ew, eh = [int(v) for v in det]
        if ew <= 0 or eh <= 0:
            continue
        aspect = float(ew) / float(eh)
        if aspect < min_aspect or aspect > max_aspect:
            continue
        filtered_boxes.append((ex, ey, ew, eh))
    if not filtered_boxes:
        return None

    expected_y = float(cfg.get("eye_expected_vertical_ratio", 0.56)) * h
    band_center_x = 0.5 * w

    def single_score(box: tuple[int, int, int, int]) -> float:
        ex, ey, ew, eh = [int(v) for v in box]
        center_y = ey + 0.5 * eh
        center_x = ex + 0.5 * ew
        return float(ew * eh) - 7.0 * abs(center_y - expected_y) - 3.0 * abs(center_x - band_center_x)

    pair: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None = None
    best_pair_score = -1e18
    min_pair_gap = float(eye_cfg.get("min_pair_gap_ratio", 0.15)) * w
    for i in range(len(filtered_boxes)):
        for j in range(i + 1, len(filtered_boxes)):
            left_box = filtered_boxes[i]
            right_box = filtered_boxes[j]
            if left_box[0] > right_box[0]:
                left_box, right_box = right_box, left_box
            left_center = np.array([left_box[0] + 0.5 * left_box[2], left_box[1] + 0.5 * left_box[3]], dtype=np.float64)
            right_center = np.array([right_box[0] + 0.5 * right_box[2], right_box[1] + 0.5 * right_box[3]], dtype=np.float64)
            horizontal_gap = float(right_center[0] - left_center[0])
            if horizontal_gap < min_pair_gap:
                continue
            y_gap = float(abs(left_center[1] - right_center[1]))
            symmetry = float(abs(0.5 * (left_center[0] + right_center[0]) - band_center_x))
            y_align = float(abs(0.5 * (left_center[1] + right_center[1]) - expected_y))
            area_term = float(np.sqrt((left_box[2] * left_box[3]) * (right_box[2] * right_box[3])))
            score = area_term - 3.5 * y_gap - 1.8 * symmetry - 1.4 * y_align
            if score > best_pair_score:
                best_pair_score = score
                pair = (left_box, right_box)

    if pair is not None:
        eyes = [pair[0], pair[1]]
    else:
        eyes = [max(filtered_boxes, key=single_score)]

    centers = [
        np.array([box[0] + 0.5 * box[2], box[1] + 0.5 * box[3]], dtype=np.float64) + roi_offset
        for box in eyes
    ]
    if len(centers) == 0:
        return None
    if len(centers) == 1:
        point = centers[0]
        confidence = 0.58
    else:
        point = 0.5 * (centers[0] + centers[1])
        confidence = 0.82
    global_boxes = [
        (
            int(round(box[0] + roi_offset[0])),
            int(round(box[1] + roi_offset[1])),
            int(box[2]),
            int(box[3]),
        )
        for box in eyes
    ]
    return DetectionResult(
        True,
        point,
        confidence,
        "eye_cascade",
        {
            "eye_boxes": global_boxes,
            "face_bbox": face_bbox,
            "direct_point": point.tolist(),
        },
    )


def _translate_box(box: tuple[int, int, int, int], offset: tuple[int, int]) -> tuple[int, int, int, int]:
    return (int(box[0] + offset[0]), int(box[1] + offset[1]), int(box[2]), int(box[3]))


def _translate_debug(debug: dict[str, Any], offset: tuple[int, int]) -> None:
    if "face_bbox" in debug and debug["face_bbox"] is not None:
        debug["face_bbox"] = _translate_box(tuple(int(v) for v in debug["face_bbox"]), offset)
    if "eye_boxes" in debug:
        debug["eye_boxes"] = [_translate_box(tuple(int(v) for v in box), offset) for box in debug["eye_boxes"]]
    if "eye_regions" in debug:
        debug["eye_regions"] = [_translate_box(tuple(int(v) for v in box), offset) for box in debug["eye_regions"]]
    for key in ("left_eye_region", "right_eye_region"):
        if key in debug and debug[key] is not None:
            debug[key] = list(_translate_box(tuple(int(v) for v in debug[key]), offset))
    if "landmarks" in debug:
        debug["landmarks"] = [
            [float(point[0]) + offset[0], float(point[1]) + offset[1]]
            for point in debug["landmarks"]
        ]
    for key in (
        "face_point",
        "direct_point",
        "left_eye_point",
        "right_eye_point",
        "nose_point",
        "left_pupil_point",
        "right_pupil_point",
        "left_pupil_coarse_point",
        "right_pupil_coarse_point",
        "left_pupil_refined_point",
        "right_pupil_refined_point",
    ):
        if key in debug and isinstance(debug[key], (list, tuple)) and len(debug[key]) == 2:
            debug[key] = [float(debug[key][0]) + offset[0], float(debug[key][1]) + offset[1]]
    for key in ("left_eye_corners", "right_eye_corners"):
        if key in debug and isinstance(debug[key], list):
            debug[key] = [
                [float(point[0]) + offset[0], float(point[1]) + offset[1]]
                for point in debug[key]
            ]


def _point_face_cost(point: np.ndarray, face_bbox: tuple[int, int, int, int], cfg: dict[str, Any]) -> float:
    x, y, w, h = face_bbox
    expected_x = x + 0.5 * w
    expected_y = y + float(cfg.get("face_expected_eye_ratio", 0.44)) * h
    norm_x = float(abs(point[0] - expected_x) / max(1.0, 0.5 * w))
    norm_y = float(abs(point[1] - expected_y) / max(1.0, 0.35 * h))
    return norm_x + 1.4 * norm_y


def detect_eye_center(image: np.ndarray, detector_cfg: dict[str, Any]) -> DetectionResult:
    method = str(detector_cfg.get("method", "yunet_eyes")).lower()
    cropped, offset = _crop_roi(image, detector_cfg)
    gray = _prepare_gray(cropped, detector_cfg)
    if gray.size == 0:
        return DetectionResult(False, None, 0.0, method, reason="empty_roi")
    if method == "darkest_blob":
        result = _detect_darkest_blob(gray, (0, 0), method, detector_cfg)
    elif method in {"darkest_point", "min_intensity"}:
        result = _detect_darkest_point(gray, (0, 0), method, detector_cfg)
    elif method in {"yunet", "yunet_eyes", "opencv_yunet", "opencv_yunet_eyes"}:
        result = _detect_yunet_eyes(cropped, detector_cfg)
        if result is None:
            result = _detect_face_assisted_legacy(gray, detector_cfg)
            result.debug["selected_source"] = "legacy_fallback"
            result.debug["fallback_reason"] = "yunet_unavailable_or_face_missing"
            result.reason = result.reason or "yunet_fallback"
    else:
        result = _detect_face_assisted(gray, detector_cfg)
    if result.success and result.point is not None:
        result.point = result.point + np.asarray(offset, dtype=np.float64)
        _translate_debug(result.debug, offset)
    return result


def _detect_face_assisted(gray: np.ndarray, cfg: dict[str, Any]) -> DetectionResult:
    yunet_detection = _detect_yunet_eyes(gray, cfg)
    if yunet_detection is not None:
        return yunet_detection
    legacy = _detect_face_assisted_legacy(gray, cfg)
    legacy.debug["selected_source"] = legacy.debug.get("selected_source", "legacy_fallback")
    legacy.debug["fallback_reason"] = "yunet_unavailable_or_face_missing"
    legacy.reason = legacy.reason or "yunet_fallback"
    return legacy


def _detect_face_assisted_legacy(gray: np.ndarray, cfg: dict[str, Any]) -> DetectionResult:
    face_bbox = _detect_face_bbox(gray, cfg)
    face_detection = _estimate_eye_from_face(gray, face_bbox, cfg) if face_bbox is not None else None
    direct_detection = _detect_eyes_with_cascade(gray, face_bbox, cfg)

    if face_detection is None and direct_detection is None:
        return _detect_darkest_blob(gray, (0, 0), "face_assisted", cfg)
    if face_detection is None:
        assert direct_detection is not None
        direct_detection.method = "eye_cascade"
        return direct_detection
    if direct_detection is None:
        face_detection.reason = "direct_eye_not_found"
        return face_detection

    assert face_detection.point is not None and direct_detection.point is not None
    disagreement_px = float(np.linalg.norm(face_detection.point - direct_detection.point))
    threshold_px = max(
        float(cfg.get("disagreement_threshold_px", 20.0)),
        float(cfg.get("disagreement_ratio", 0.12)) * float(face_bbox[2] if face_bbox is not None else 0.0),
    )
    if disagreement_px <= threshold_px:
        face_w = max(1e-6, float(face_detection.confidence))
        direct_w = max(1e-6, float(direct_detection.confidence))
        merged = (face_w * face_detection.point + direct_w * direct_detection.point) / (face_w + direct_w)
        merged_confidence = min(1.0, max(face_detection.confidence, direct_detection.confidence) + 0.08)
        return DetectionResult(
            True,
            merged,
            merged_confidence,
            "face_assisted",
            {
                "face_bbox": face_bbox,
                "face_point": face_detection.point.tolist(),
                "direct_point": direct_detection.point.tolist(),
                "agreement_error_px": disagreement_px,
                "selected_source": "fused",
                "eye_boxes": direct_detection.debug.get("eye_boxes", []),
                "eye_regions": face_detection.debug.get("eye_regions", []),
            },
        )

    assert face_bbox is not None
    face_cost = _point_face_cost(face_detection.point, face_bbox, cfg)
    direct_cost = _point_face_cost(direct_detection.point, face_bbox, cfg)
    if direct_cost + 0.08 < face_cost:
        chosen = direct_detection
        chosen.debug["face_point"] = face_detection.point.tolist()
        chosen.debug["agreement_error_px"] = disagreement_px
        chosen.debug["selected_source"] = "eye_cascade"
        chosen.reason = "face_disagreement_cascade_selected"
        return chosen
    face_detection.debug["direct_point"] = direct_detection.point.tolist()
    face_detection.debug["agreement_error_px"] = disagreement_px
    face_detection.debug["selected_source"] = "face_assisted"
    face_detection.reason = "face_disagreement_face_selected"
    return face_detection


def _detect_darkest_blob(gray: np.ndarray, offset: tuple[int, int], method: str,
                         cfg: dict[str, Any]) -> DetectionResult:
    threshold = int(cfg.get("threshold", 65))
    min_area = float(cfg.get("min_area", 20.0))
    max_area = float(cfg.get("max_area", 4000.0))
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    kernel_size = max(1, int(cfg.get("morph_kernel", 5)))
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[float, np.ndarray, dict[str, float]]] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        circularity = 0.0 if perimeter <= 1e-6 else float(4.0 * np.pi * area / (perimeter * perimeter))
        if circularity < float(cfg.get("min_circularity", 0.15)):
            continue
        moments = cv2.moments(contour)
        if abs(moments["m00"]) <= 1e-6:
            continue
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
        darkness = 1.0 - float(cv2.mean(gray, mask=mask)[0] / 255.0)
        score = darkness * max(0.1, circularity) * np.sqrt(area)
        candidates.append(
            (
                score,
                np.array([cx, cy], dtype=np.float64),
                {"area": area, "circularity": circularity, "darkness": darkness},
            )
        )

    if not candidates:
        return DetectionResult(False, None, 0.0, method, {"threshold": threshold}, "no_dark_blob_detected")

    score, point, debug = max(candidates, key=lambda item: item[0])
    global_point = point + np.array(offset, dtype=np.float64)
    confidence = min(1.0, float(score / max(1.0, float(cfg.get("confidence_scale", 25.0)))))
    debug["threshold"] = float(threshold)
    return DetectionResult(True, global_point, confidence, method, debug)


def _detect_darkest_point(gray: np.ndarray, offset: tuple[int, int], method: str,
                          cfg: dict[str, Any]) -> DetectionResult:
    min_index = int(np.argmin(gray))
    y, x = np.unravel_index(min_index, gray.shape)
    radius = int(cfg.get("centroid_radius", 6))
    x0, y0 = max(0, x - radius), max(0, y - radius)
    x1, y1 = min(gray.shape[1], x + radius + 1), min(gray.shape[0], y + radius + 1)
    patch = gray[y0:y1, x0:x1].astype(np.float64)
    yy, xx = np.indices(patch.shape)
    weights = np.maximum(float(cfg.get("point_background", 255)) - patch, 0.0)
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
    global_point = point + np.array(offset, dtype=np.float64)
    confidence = float((255.0 - gray[y, x]) / 255.0)
    return DetectionResult(True, global_point, confidence, method, {"min_value": int(gray[y, x])})
