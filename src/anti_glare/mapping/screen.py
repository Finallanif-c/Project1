from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from anti_glare.config_io import load_yaml, save_yaml
from anti_glare.types import ScreenHit
from anti_glare.utils.geometry import normalize


def load_screen_config(path: str | Path) -> dict[str, Any]:
    return load_yaml(path)


def build_screen_config(
    width_px: int,
    height_px: int,
    C0: np.ndarray,
    C1: np.ndarray,
    C2: np.ndarray,
    C3: np.ndarray,
    display_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    screen_cfg = {
        "screen": {
            "width_px": int(width_px),
            "height_px": int(height_px),
            "corners_world": {
                "C0": np.asarray(C0, dtype=np.float64).tolist(),
                "C1": np.asarray(C1, dtype=np.float64).tolist(),
                "C2": np.asarray(C2, dtype=np.float64).tolist(),
                "C3": np.asarray(C3, dtype=np.float64).tolist(),
            },
        },
        "display": {
            "monitor_index": 0,
            "fullscreen": True,
            "spot_radius_px": 80,
            "edge_softness_px": 20,
            "light_shape_scale": 1.0,
            "min_light_shape_radius_px": 8.0,
            "invert_y": False,
            "debug_visualization": True,
            "test_screen_centered": False,
            "test_screen_zoom": 1.0,
            "screen_adjustment_enabled": False,
            "screen_adjustment_step_m": 0.005,
        },
    }
    if display_cfg:
        screen_cfg["display"].update(display_cfg)
    _screen_vectors(screen_cfg)
    return screen_cfg


def save_screen_config(
    output_path: str | Path,
    width_px: int,
    height_px: int,
    C0: np.ndarray,
    C1: np.ndarray,
    C2: np.ndarray,
    C3: np.ndarray,
    display_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    screen_cfg = build_screen_config(width_px, height_px, C0, C1, C2, C3, display_cfg=display_cfg)
    save_yaml(output_path, screen_cfg)
    return screen_cfg


def _screen_vectors(screen_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    corners = screen_cfg["screen"]["corners_world"]
    C0 = np.asarray(corners["C0"], dtype=np.float64)
    C1 = np.asarray(corners["C1"], dtype=np.float64)
    C2 = np.asarray(corners["C2"], dtype=np.float64)
    C3 = np.asarray(corners["C3"], dtype=np.float64)
    u_top = C1 - C0
    u_bottom = C2 - C3
    v_left = C3 - C0
    v_right = C2 - C1
    W_top = float(np.linalg.norm(u_top))
    W_bottom = float(np.linalg.norm(u_bottom))
    H_left = float(np.linalg.norm(v_left))
    H_right = float(np.linalg.norm(v_right))
    if min(W_top, W_bottom, H_left, H_right) <= 1e-9:
        raise ValueError("Screen corners define zero width or zero height.")

    diagonal = max(float(np.linalg.norm(C2 - C0)), float(np.linalg.norm(C1 - C3)), 1e-9)
    plane_normal = normalize(np.cross(u_top, v_left))
    c2_plane_distance = abs(float(np.dot(plane_normal, C2 - C0)))
    if c2_plane_distance > max(0.002, 0.02 * diagonal):
        raise ValueError("Screen corners are not coplanar enough for a flat screen.")

    expected_C2 = C1 + C3 - C0
    closure_error = float(np.linalg.norm(C2 - expected_C2))
    if closure_error > max(0.01, 0.05 * diagonal):
        raise ValueError(
            "Screen corners are inconsistent. Ensure C0/C1/C2/C3 describe the same rectangle in order."
        )

    u = 0.5 * (u_top + u_bottom)
    v = 0.5 * (v_left + v_right)
    W = 0.5 * (W_top + W_bottom)
    H = 0.5 * (H_left + H_right)
    n = np.cross(u, v)
    if np.linalg.norm(n) <= 1e-9:
        raise ValueError("Screen corners are degenerate or collinear.")
    return C0, u, v, W, H


def compute_screen_hit(P_eye_world: np.ndarray, P_light_world: np.ndarray,
                       screen_cfg: dict[str, Any]) -> ScreenHit:
    """
    Map a 3D eye/light pair into screen pixels.

    Coordinate convention:
    - All input 3D points are expressed in the unified world frame.
    - The screen plane is defined by the world-space corners C0, C1, C2, C3.
    - The line of sight is the segment from P_eye_world to P_light_world.
      Only intersections between the eye and the light source are considered valid.
    """
    P_eye = np.asarray(P_eye_world, dtype=np.float64)
    P_light = np.asarray(P_light_world, dtype=np.float64)
    C0, u, v, W, H = _screen_vectors(screen_cfg)
    ray = P_light - P_eye
    if np.linalg.norm(ray) <= 1e-9:
        return ScreenHit(False, "eye_and_light_coincident", None, None, None, None)
    n = np.cross(u, v)
    denom = float(np.dot(n, ray))
    if abs(denom) < 1e-9:
        return ScreenHit(False, "line_parallel_to_screen_plane", None, None, None, None)
    t = float(np.dot(n, (C0 - P_eye)) / denom)
    if t < 0.0:
        return ScreenHit(False, "intersection_behind_eye", None, None, None, None)
    if t > 1.0:
        return ScreenHit(False, "intersection_beyond_light", None, None, None, None)
    P_hit = P_eye + t * ray
    u_hat = normalize(u)
    v_hat = normalize(v)
    alpha = float(np.dot(P_hit - C0, u_hat) / W)
    beta = float(np.dot(P_hit - C0, v_hat) / H)
    display_cfg = screen_cfg.get("display", {})
    if not (0.0 <= alpha <= 1.0 and 0.0 <= beta <= 1.0):
        return ScreenHit(False, "intersection_outside_screen", P_hit, alpha, beta, None)
    width_px = int(screen_cfg["screen"]["width_px"])
    height_px = int(screen_cfg["screen"]["height_px"])
    if bool(display_cfg.get("invert_y", True)):
        beta_px = 1.0 - beta
    else:
        beta_px = beta
    x_px = alpha * (width_px - 1)
    y_px = beta_px * (height_px - 1)
    return ScreenHit(True, None, P_hit, alpha, beta, (x_px, y_px))
