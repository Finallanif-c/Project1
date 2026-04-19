from __future__ import annotations

import json
import logging
import platform
import subprocess
from dataclasses import dataclass
from typing import Any

import cv2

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
    for prop_name, prop_id in [("exposure", cv2.CAP_PROP_EXPOSURE), ("gain", cv2.CAP_PROP_GAIN)]:
        if prop_name in capture_cfg:
            cap.set(prop_id, float(capture_cfg[prop_name]))

    if hasattr(cv2, "CAP_PROP_BACKLIGHT"):
        backlight_value = None
        if "backlight" in capture_cfg:
            backlight_value = capture_cfg["backlight"]
        elif "backlight_contrast" in capture_cfg:
            backlight_value = capture_cfg["backlight_contrast"]
        if backlight_value is not None:
            cap.set(cv2.CAP_PROP_BACKLIGHT, float(backlight_value))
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
