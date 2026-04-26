from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.capture.devices import enumerate_camera_indices, list_os_camera_hints, open_capture
from anti_glare.config_io import load_yaml, save_yaml
from anti_glare.capture.sources import open_sources_from_camera_config, placeholder_frame, release_sources
from anti_glare.utils.ui import is_quit_key, wait_for_quit_key

LOGGER = logging.getLogger(__name__)

ROLE_ORDER = ["face_left", "face_right", "light_left", "light_right"]
DEFAULT_NAME_HINTS = {
    "face_left": "2M",
    "face_right": "2M",
    "light_left": "XC-CAMERA",
    "light_right": "XC-CAMERA",
}


def default_camera_config() -> dict[str, Any]:
    return {
        "devices": {
            role: {
                "preferred_name": DEFAULT_NAME_HINTS.get(role, ""),
                "backend": "dshow",
                "bind_mode": "manual_confirm",
                "saved_index": None,
            }
            for role in ROLE_ORDER
        },
        "capture": {
            "width": 1280,
            "height": 720,
            "fps": 30,
            "mjpeg": True,
            "buffer_size": 1,
            "auto_exposure": False,
            "control_apply_attempts": 2,
            "control_warmup_frames": 1,
            "control_settle_ms": 60,
            "control_verify_tolerance": 0.75,
            "reconnect_interval_s": 0.5,
            "reconnect_max_interval_s": 3.0,
        },
    }


def _annotate(frame: np.ndarray, *lines: str) -> np.ndarray:
    canvas = frame.copy()
    y = 30
    for line in lines:
        cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y += 30
    return canvas


def run_binding_wizard(output_path: str | Path, max_devices: int = 12,
                       backend: str = "dshow", capture_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    capture_cfg = capture_cfg or default_camera_config()["capture"]
    probes = enumerate_camera_indices(max_devices=max_devices, backend=backend, capture_cfg=capture_cfg)
    if not probes:
        raise RuntimeError("No readable cameras were found. Check backend/cables/drivers first.")

    hints = list_os_camera_hints()
    if hints:
        LOGGER.info("OS device hints (manual confirmation is still authoritative when names repeat):")
        for hint in hints:
            LOGGER.info("  %s", hint)

    config = default_camera_config()
    config["capture"] = capture_cfg
    assignments: dict[str, int] = {}
    available_roles = ROLE_ORDER.copy()

    keymap = {
        ord("1"): "face_left",
        ord("2"): "face_right",
        ord("3"): "light_left",
        ord("4"): "light_right",
    }

    window_name = "camera_binding_wizard"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    for probe in probes:
        cap = open_capture(probe.index, probe.backend, capture_cfg)
        if not cap.isOpened():
            continue
        LOGGER.info("Previewing camera index %s (%sx%s).", probe.index, probe.width, probe.height)
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)
            lines = [
                f"Camera index: {probe.index}  backend: {probe.backend}",
                "Press 1=face_left 2=face_right 3=light_left 4=light_right",
                f"Remaining roles: {', '.join(available_roles)}",
                "Press s to skip this camera, q/Esc to finish wizard",
            ]
            preview = _annotate(frame, *lines)
            cv2.imshow(window_name, preview)
            key = cv2.waitKey(10) & 0xFF
            if key == ord("s"):
                break
            if is_quit_key(key):
                available_roles = []
                break
            if key in keymap:
                role = keymap[key]
                assignments[role] = probe.index
                if role in available_roles:
                    available_roles.remove(role)
                LOGGER.info("Assigned camera index %s -> %s", probe.index, role)
                break
        cap.release()
        if not available_roles:
            break

    cv2.destroyWindow(window_name)
    missing = [role for role in ROLE_ORDER if role not in assignments]
    if missing:
        raise RuntimeError(f"Binding wizard incomplete. Missing roles: {missing}")

    for role, index in assignments.items():
        config["devices"][role]["saved_index"] = int(index)
        config["devices"][role]["backend"] = backend
        config["devices"][role]["bind_mode"] = "manual_confirm"

    save_yaml(output_path, config)
    LOGGER.info("Saved camera bindings to %s", output_path)
    return config


def preview_bound_cameras(config_path: str | Path, roles: list[str] | None = None) -> None:
    camera_cfg = load_yaml(config_path)
    sources = open_sources_from_camera_config(camera_cfg, roles=roles or ROLE_ORDER)
    window_name = "camera_preview"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        while True:
            frames: dict[str, np.ndarray] = {}
            for role, source in sources.items():
                packet = source.read()
                if packet is None:
                    frames[role] = placeholder_frame((360, 640, 3), f"{role}: no signal")
                    continue
                frames[role] = _annotate(packet.image, role, f"t={packet.timestamp:.3f}", "Press q or Esc to exit")
            mosaic = make_mosaic(frames, roles or ROLE_ORDER)
            cv2.imshow(window_name, mosaic)
            if wait_for_quit_key():
                break
    finally:
        release_sources(sources)
        cv2.destroyWindow(window_name)


def make_mosaic(frames: dict[str, np.ndarray], roles: list[str]) -> np.ndarray:
    ordered = []
    for role in roles:
        frame = frames.get(role)
        if frame is None:
            frame = placeholder_frame((360, 640, 3), f"{role}: missing")
        resized = cv2.resize(frame, (640, 360))
        ordered.append(resized)
    while len(ordered) < 4:
        ordered.append(placeholder_frame((360, 640, 3), "unused"))
    top = np.hstack(ordered[:2])
    bottom = np.hstack(ordered[2:4])
    return np.vstack([top, bottom])


def record_bound_cameras(config_path: str | Path, output_dir: str | Path, duration_s: float = 30.0,
                         roles: list[str] | None = None, codec: str = "MJPG") -> dict[str, str]:
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    camera_cfg = load_yaml(config_path)
    sources = open_sources_from_camera_config(camera_cfg, roles=roles or ROLE_ORDER)
    capture_cfg = camera_cfg.get("capture", {})
    fps = float(capture_cfg.get("fps", 30))
    writers: dict[str, cv2.VideoWriter] = {}
    timestamps: dict[str, list[float]] = {role: [] for role in sources}
    written_paths: dict[str, str] = {}
    window_name = "camera_recording"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        for role, source in sources.items():
            packet = source.read()
            if packet is None:
                raise RuntimeError(f"Source '{role}' produced no initial frame.")
            height, width = packet.image.shape[:2]
            path = str(output_root / f"{role}.avi")
            writers[role] = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (width, height))
            writers[role].write(packet.image)
            timestamps[role].append(packet.timestamp)
            written_paths[role] = path
        start = cv2.getTickCount() / cv2.getTickFrequency()
        while True:
            now = cv2.getTickCount() / cv2.getTickFrequency()
            if now - start >= duration_s:
                break
            frames: dict[str, np.ndarray] = {}
            for role, source in sources.items():
                packet = source.read()
                if packet is None:
                    continue
                writers[role].write(packet.image)
                timestamps[role].append(packet.timestamp)
                frames[role] = _annotate(packet.image, role, f"{packet.timestamp:.3f}", "Recording... q/Esc to stop")
            cv2.imshow(window_name, make_mosaic(frames, roles or ROLE_ORDER))
            if wait_for_quit_key():
                break
    finally:
        for writer in writers.values():
            writer.release()
        release_sources(sources)
        cv2.destroyWindow(window_name)
    np.savez(output_root / "timestamps.npz", **{role: np.asarray(values) for role, values in timestamps.items()})
    return written_paths


def load_camera_config(config_path: str | Path) -> dict[str, Any]:
    return load_yaml(config_path)
