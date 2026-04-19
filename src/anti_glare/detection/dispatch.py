from __future__ import annotations

from typing import Any

import numpy as np

from anti_glare.detection.bright_spot import detect_bright_spot
from anti_glare.detection.eye_center import detect_eye_center
from anti_glare.types import DetectionResult


def detector_kind(detector_cfg: dict[str, Any], default_kind: str = "bright_spot") -> str:
    return str(
        detector_cfg.get("kind", detector_cfg.get("target", detector_cfg.get("detector_kind", default_kind)))
    ).lower()


def detect_target(image: np.ndarray, detector_cfg: dict[str, Any], default_kind: str = "bright_spot") -> DetectionResult:
    kind = detector_kind(detector_cfg, default_kind=default_kind)
    if kind in {"bright_spot", "spot", "light", "blob"}:
        result = detect_bright_spot(image, detector_cfg)
    elif kind in {"eye", "eye_center", "pupil"}:
        result = detect_eye_center(image, detector_cfg)
    else:
        raise ValueError(f"Unsupported detector kind: {kind}")

    min_confidence = float(detector_cfg.get("min_confidence", 0.0))
    if result.success and result.point is not None and result.confidence < min_confidence:
        debug = dict(result.debug)
        debug["min_confidence"] = min_confidence
        return DetectionResult(
            False,
            None,
            result.confidence,
            result.method,
            debug=debug,
            reason="low_confidence",
        )
    return result
