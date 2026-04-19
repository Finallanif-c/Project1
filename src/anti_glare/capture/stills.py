from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.capture.binding import make_mosaic
from anti_glare.capture.sources import open_sources_from_camera_config, placeholder_frame, release_sources
from anti_glare.types import FramePacket
from anti_glare.utils.ui import is_quit_key

LOGGER = logging.getLogger(__name__)


def _annotate(frame: np.ndarray, *lines: str) -> np.ndarray:
    canvas = frame.copy()
    y = 30
    for line in lines:
        cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        y += 30
    return canvas


def _save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save image: {path}")


def capture_synchronized_stills(
    camera_cfg: dict[str, Any],
    roles: list[str],
    output_dir: str | Path,
    overlay_lines: list[str],
    timeout_s: float | None = None,
    max_shots: int | None = None,
    auto_finish_after_capture: bool = False,
    image_suffix: str = ".png",
) -> dict[str, Any]:
    session_dir = Path(output_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    role_dirs = {role: session_dir / role for role in roles}
    sources = open_sources_from_camera_config(camera_cfg, roles=roles)
    timestamps: dict[str, list[float]] = {role: [] for role in roles}
    saved_paths: dict[str, list[str]] = {role: [] for role in roles}
    latest_packets: dict[str, FramePacket | None] = {role: None for role in roles}
    shot_index = 0
    window_name = "manual_still_capture"
    start = cv2.getTickCount() / cv2.getTickFrequency()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1600, 900)

    try:
        while True:
            frames: dict[str, np.ndarray] = {}
            for role, source in sources.items():
                packet = source.read()
                if packet is not None:
                    latest_packets[role] = packet
                latest = latest_packets[role]
                if latest is None:
                    frames[role] = placeholder_frame((360, 640, 3), f"{role}: waiting for frame")
                    continue
                remaining = ""
                if max_shots is not None:
                    remaining = f"shots {shot_index}/{max_shots}"
                help_lines = [
                    role,
                    f"t={latest.timestamp:.3f}",
                    *overlay_lines,
                    "Press c or Space to capture",
                    "Press q or Esc to finish",
                ]
                if remaining:
                    help_lines.append(remaining)
                frames[role] = _annotate(latest.image, *help_lines)

            cv2.imshow(window_name, make_mosaic(frames, roles))
            key = cv2.waitKey(10) & 0xFF
            if is_quit_key(key):
                break
            if key in {ord("c"), ord("C"), 32}:
                missing = [role for role, packet in latest_packets.items() if packet is None]
                if missing:
                    LOGGER.warning("Cannot capture yet; missing live frames for roles: %s", ", ".join(missing))
                    continue
                stem = f"shot_{shot_index:04d}"
                for role, packet in latest_packets.items():
                    assert packet is not None
                    image_path = role_dirs[role] / f"{stem}{image_suffix}"
                    _save_image(image_path, packet.image)
                    timestamps[role].append(float(packet.timestamp))
                    saved_paths[role].append(str(image_path))
                LOGGER.info("Captured synchronized shot %s in %s", shot_index, session_dir)
                shot_index += 1
                if auto_finish_after_capture:
                    break
                if max_shots is not None and shot_index >= max_shots:
                    break
            if timeout_s is not None:
                now = cv2.getTickCount() / cv2.getTickFrequency()
                if now - start >= timeout_s:
                    LOGGER.info("Still capture timed out after %.2f s", timeout_s)
                    break
    finally:
        release_sources(sources)
        cv2.destroyWindow(window_name)

    timestamp_files: dict[str, str] = {}
    for role, values in timestamps.items():
        path = role_dirs[role] / "timestamps.npy"
        np.save(path, np.asarray(values, dtype=np.float64))
        timestamp_files[role] = str(path)
    timestamps_path = session_dir / "timestamps.npz"
    np.savez(
        timestamps_path,
        **{role: np.asarray(values, dtype=np.float64) for role, values in timestamps.items()},
    )
    return {
        "capture_mode": "manual_stills",
        "images": {role: str(role_dirs[role]) for role in roles},
        "captured_files": saved_paths,
        "timestamp_files": timestamp_files,
        "timestamps_path": str(timestamps_path),
        "num_shots": int(shot_index),
    }
