from __future__ import annotations

import json
import logging
import platform
import subprocess
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

BACKENDS = {
    "any": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
    "ffmpeg": cv2.CAP_FFMPEG,
}


@dataclass(slots=True)
class CameraProbe:
    index: int
    backend: str
    width: int
    height: int


def _capture_label(index: int, backend: str, capture_cfg: dict[str, Any]) -> str:
    label = capture_cfg.get("_camera_label")
    if label:
        return f"{label} (index={index}, backend={backend})"
    return f"index={index}, backend={backend}"


def _safe_set(cap: cv2.VideoCapture, prop_id: int, value: float) -> bool:
    try:
        return bool(cap.set(prop_id, float(value)))
    except Exception:
        return False


def _safe_get(cap: cv2.VideoCapture, prop_id: int) -> float | None:
    try:
        value = float(cap.get(prop_id))
    except Exception:
        return None
    if np.isnan(value) or np.isinf(value):  # type: ignore[name-defined]
        return None
    return value


def _supports_prop(prop_name: str) -> bool:
    return hasattr(cv2, prop_name)


def _manual_controls_requested(capture_cfg: dict[str, Any]) -> bool:
    return any(key in capture_cfg for key in ("exposure", "gain", "backlight", "backlight_contrast"))


def _auto_exposure_target(backend: str, capture_cfg: dict[str, Any]) -> float | None:
    if not _supports_prop("CAP_PROP_AUTO_EXPOSURE"):
        return None
    if "auto_exposure" in capture_cfg:
        enabled = bool(capture_cfg["auto_exposure"])
    elif _manual_controls_requested(capture_cfg):
        enabled = False
    else:
        return None

    if enabled:
        return float(capture_cfg.get("auto_exposure_auto_value", 0.75))
    if backend.lower() in {"dshow", "msmf", "any"}:
        return float(capture_cfg.get("auto_exposure_manual_value", 0.25))
    return float(capture_cfg.get("auto_exposure_manual_value", 0.25))


def _control_targets(backend: str, capture_cfg: dict[str, Any]) -> list[tuple[str, int, float]]:
    targets: list[tuple[str, int, float]] = []
    auto_exposure_value = _auto_exposure_target(backend, capture_cfg)
    if auto_exposure_value is not None and _supports_prop("CAP_PROP_AUTO_EXPOSURE"):
        targets.append(("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, auto_exposure_value))
    if "exposure" in capture_cfg and _supports_prop("CAP_PROP_EXPOSURE"):
        targets.append(("exposure", cv2.CAP_PROP_EXPOSURE, float(capture_cfg["exposure"])))
    if "gain" in capture_cfg and _supports_prop("CAP_PROP_GAIN"):
        targets.append(("gain", cv2.CAP_PROP_GAIN, float(capture_cfg["gain"])))
    backlight_value = None
    if "backlight" in capture_cfg:
        backlight_value = capture_cfg["backlight"]
    elif "backlight_contrast" in capture_cfg:
        backlight_value = capture_cfg["backlight_contrast"]
    if backlight_value is not None and _supports_prop("CAP_PROP_BACKLIGHT"):
        targets.append(("backlight", cv2.CAP_PROP_BACKLIGHT, float(backlight_value)))
    return targets


def _apply_controls(cap: cv2.VideoCapture, index: int, backend: str, capture_cfg: dict[str, Any], phase: str) -> None:
    targets = _control_targets(backend, capture_cfg)
    if not targets:
        return
    attempts = max(1, int(capture_cfg.get("control_apply_attempts", 2)))
    settle_ms = max(0.0, float(capture_cfg.get("control_settle_ms", 60.0)))
    label = _capture_label(index, backend, capture_cfg)
    for attempt in range(attempts):
        for name, prop_id, value in targets:
            ok = _safe_set(cap, prop_id, value)
            if not ok:
                LOGGER.debug("Failed to set %s=%s for %s during %s attempt %s.", name, value, label, phase, attempt + 1)
        if attempt + 1 < attempts and settle_ms > 0.0:
            time.sleep(settle_ms / 1000.0)


def _warmup_capture(cap: cv2.VideoCapture, capture_cfg: dict[str, Any]) -> None:
    frames = max(0, int(capture_cfg.get("control_warmup_frames", 1 if _manual_controls_requested(capture_cfg) else 0)))
    for _ in range(frames):
        try:
            cap.read()
        except Exception:
            break


def _verify_controls(cap: cv2.VideoCapture, index: int, backend: str, capture_cfg: dict[str, Any]) -> None:
    targets = _control_targets(backend, capture_cfg)
    if not targets:
        return
    tolerance = max(0.0, float(capture_cfg.get("control_verify_tolerance", 0.75)))
    warn_on_auto_exposure_mismatch = bool(capture_cfg.get("warn_on_auto_exposure_mismatch", False))
    label = _capture_label(index, backend, capture_cfg)
    for name, prop_id, expected in targets:
        actual = _safe_get(cap, prop_id)
        if actual is None:
            LOGGER.warning("Camera control verification unavailable for %s: %s could not be read back.", label, name)
            continue
        if abs(actual - expected) > tolerance:
            if name == "auto_exposure" and not warn_on_auto_exposure_mismatch:
                LOGGER.debug(
                    "Camera auto_exposure readback mismatch for %s: requested=%s actual=%s. "
                    "Continuing because many drivers expose this control unreliably.",
                    label,
                    expected,
                    actual,
                )
                continue
            LOGGER.warning(
                "Camera control mismatch for %s: %s requested=%s actual=%s. Driver may be ignoring the setting.",
                label,
                name,
                expected,
                actual,
            )


def backend_id_from_name(name: str | None) -> int:
    if not name:
        return cv2.CAP_ANY
    lowered = name.lower()
    if lowered not in BACKENDS:
        raise ValueError(f"Unsupported backend name: {name}")
    return BACKENDS[lowered]


def open_capture(index: int, backend: str, capture_cfg: dict[str, Any] | None = None) -> cv2.VideoCapture:
    capture_cfg = capture_cfg or {}
    cap = cv2.VideoCapture(index, backend_id_from_name(backend))
    if not cap.isOpened():
        return cap
    if capture_cfg.get("width"):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(capture_cfg["width"]))
    if capture_cfg.get("height"):
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(capture_cfg["height"]))
    if capture_cfg.get("fps"):
        cap.set(cv2.CAP_PROP_FPS, float(capture_cfg["fps"]))
    if capture_cfg.get("mjpeg"):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if "buffer_size" in capture_cfg and hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, float(capture_cfg["buffer_size"]))
    _apply_controls(cap, index, backend, capture_cfg, phase="initial")
    _warmup_capture(cap, capture_cfg)
    _apply_controls(cap, index, backend, capture_cfg, phase="post_warmup")
    _verify_controls(cap, index, backend, capture_cfg)
    return cap


def enumerate_camera_indices(max_devices: int = 12, backend: str = "dshow",
                             capture_cfg: dict[str, Any] | None = None) -> list[CameraProbe]:
    probes: list[CameraProbe] = []
    for index in range(max_devices):
        cap = open_capture(index, backend, capture_cfg)
        try:
            if not cap.isOpened():
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            probes.append(CameraProbe(index=index, backend=backend, width=width, height=height))
        finally:
            cap.release()
    return probes


def list_os_camera_hints() -> list[dict[str, str]]:
    hints: list[dict[str, str]] = []
    try:
        from pygrabber.dshow_graph import FilterGraph  # type: ignore

        graph = FilterGraph()
        for order, name in enumerate(graph.get_input_devices()):
            hints.append({"name": str(name), "index_hint": str(order), "source": "pygrabber"})
        if hints:
            return hints
    except Exception:
        pass

    if platform.system().lower() != "windows":
        return hints

    command = (
        "Get-CimInstance Win32_PnPEntity | "
        "Where-Object { $_.Name -match 'camera|cam|video|imaging|uvc' } | "
        "Select-Object Name, PNPDeviceID | ConvertTo-Json -Depth 2"
    )
    try:
        completed = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return hints
        payload = json.loads(completed.stdout)
        if isinstance(payload, dict):
            payload = [payload]
        for item in payload:
            if not isinstance(item, dict):
                continue
            hints.append(
                {
                    "name": str(item.get("Name", "")),
                    "device_id": str(item.get("PNPDeviceID", "")),
                    "source": "powershell",
                }
            )
    except Exception as exc:
        LOGGER.debug("Failed to query OS camera hints: %s", exc)
    return hints
