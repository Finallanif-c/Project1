from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.capture.devices import open_capture
from anti_glare.types import FramePacket

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class SourceSpec:
    kind: str
    value: str | int
    backend: str = "dshow"
    capture_cfg: dict[str, Any] | None = None


class FrameSource:
    role: str

    def read(self) -> FramePacket | None:  # pragma: no cover - interface
        raise NotImplementedError

    def release(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError


class CameraSource(FrameSource):
    def __init__(self, role: str, index: int, backend: str = "dshow",
                 capture_cfg: dict[str, Any] | None = None) -> None:
        self.role = role
        self.index = index
        self.backend = backend
        self.capture_cfg = dict(capture_cfg or {})
        self.reconnect_interval_s = max(0.05, float(self.capture_cfg.get("reconnect_interval_s", 0.5)))
        self.reconnect_max_interval_s = max(
            self.reconnect_interval_s,
            float(self.capture_cfg.get("reconnect_max_interval_s", 3.0)),
        )
        self._reconnect_wait_s = self.reconnect_interval_s
        self._next_reconnect_time = 0.0
        self._disconnected = False
        self._last_disconnect_log_time = 0.0
        self.cap: cv2.VideoCapture | None = None
        self.frame_index = 0
        if not self._ensure_capture():
            LOGGER.warning(
                "Camera index %s for role '%s' is not available at startup; waiting for reconnection.",
                self.index,
                self.role,
            )

    def _try_open_capture(self) -> cv2.VideoCapture | None:
        capture_cfg = dict(self.capture_cfg)
        capture_cfg["_camera_label"] = self.role
        cap = open_capture(self.index, self.backend, capture_cfg)
        if cap.isOpened():
            return cap
        cap.release()
        return None

    def _mark_disconnected(self, reason: str) -> None:
        now = time.time()
        if (not self._disconnected) or (now - self._last_disconnect_log_time >= 2.0):
            LOGGER.warning(
                "Camera '%s' (index=%s) disconnected: %s. Retrying in %.2fs.",
                self.role,
                self.index,
                reason,
                self._reconnect_wait_s,
            )
            self._last_disconnect_log_time = now
        self._disconnected = True
        self._next_reconnect_time = now + self._reconnect_wait_s
        self._reconnect_wait_s = min(self.reconnect_max_interval_s, self._reconnect_wait_s * 1.5)

    def _mark_recovered(self) -> None:
        if self._disconnected:
            LOGGER.info(
                "Camera '%s' (index=%s) reconnected successfully.",
                self.role,
                self.index,
            )
        self._disconnected = False
        self._next_reconnect_time = 0.0
        self._reconnect_wait_s = self.reconnect_interval_s

    def _ensure_capture(self) -> bool:
        if self.cap is not None and self.cap.isOpened():
            return True
        now = time.time()
        if now < self._next_reconnect_time:
            return False
        new_cap = self._try_open_capture()
        if new_cap is None:
            self._mark_disconnected("open_capture_failed")
            return False
        if self.cap is not None:
            self.cap.release()
        self.cap = new_cap
        self._mark_recovered()
        return True

    def read(self) -> FramePacket | None:
        if not self._ensure_capture():
            return None
        assert self.cap is not None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.release()
            self.cap = None
            self._mark_disconnected("frame_read_failed")
            return None
        packet = FramePacket(role=self.role, image=frame, timestamp=time.time(), frame_index=self.frame_index)
        self.frame_index += 1
        return packet

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class VideoFileSource(FrameSource):
    def __init__(self, role: str, path: str | Path, timestamps: np.ndarray | None = None) -> None:
        self.role = role
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        self.frame_index = 0
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video file '{self.path}' for role '{role}'.")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1e-6 else 30.0
        self.timestamps = None if timestamps is None else np.asarray(timestamps, dtype=np.float64).reshape(-1)

    def read(self) -> FramePacket | None:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        if self.timestamps is not None and self.frame_index < len(self.timestamps):
            timestamp = float(self.timestamps[self.frame_index])
        else:
            timestamp = self.frame_index / self.fps
        packet = FramePacket(role=self.role, image=frame, timestamp=timestamp, frame_index=self.frame_index)
        self.frame_index += 1
        return packet

    def release(self) -> None:
        self.cap.release()


def open_sources_from_camera_config(camera_cfg: dict[str, Any], roles: list[str] | None = None) -> dict[str, FrameSource]:
    roles = roles or list(camera_cfg.get("devices", {}).keys())
    capture_cfg = camera_cfg.get("capture", {})
    sources: dict[str, FrameSource] = {}
    for role in roles:
        device_cfg = camera_cfg["devices"].get(role)
        if not device_cfg:
            raise KeyError(f"Missing camera binding for role '{role}'.")
        index = device_cfg.get("saved_index")
        if index is None:
            raise ValueError(f"Role '{role}' has no saved_index in camera config.")
        source = CameraSource(
            role=role,
            index=int(index),
            backend=str(device_cfg.get("backend", "dshow")),
            capture_cfg={**capture_cfg, **device_cfg.get("capture_overrides", {})},
        )
        sources[role] = source
    return sources


def open_sources_from_video_map(
    video_map: dict[str, str],
    timestamp_map: dict[str, np.ndarray] | None = None,
) -> dict[str, FrameSource]:
    timestamp_map = timestamp_map or {}
    return {
        role: VideoFileSource(role, path, timestamps=timestamp_map.get(role))
        for role, path in video_map.items()
    }


def load_timestamps_npz(path: str | Path) -> dict[str, np.ndarray]:
    npz_path = Path(path)
    if not npz_path.exists():
        raise FileNotFoundError(f"Timestamp file not found: {npz_path}")
    with np.load(str(npz_path)) as data:
        return {key: np.asarray(data[key], dtype=np.float64) for key in data.files}


def release_sources(sources: dict[str, FrameSource]) -> None:
    for source in sources.values():
        try:
            source.release()
        except Exception as exc:
            LOGGER.warning("Failed to release source '%s': %s", source.role, exc)


def placeholder_frame(shape: tuple[int, int, int], text: str) -> np.ndarray:
    canvas = np.zeros(shape, dtype=np.uint8)
    cv2.putText(canvas, text, (20, shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return canvas
