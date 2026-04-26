from __future__ import annotations

import copy
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.calibration.mono import calibrate_mono_camera
from anti_glare.calibration.stereo import calibrate_stereo_pair
from anti_glare.capture.binding import ROLE_ORDER, preview_bound_cameras
from anti_glare.capture.stills import capture_synchronized_stills
from anti_glare.capture.sources import load_timestamps_npz, open_sources_from_camera_config
from anti_glare.config_io import load_yaml, save_yaml
from anti_glare.detection.dark_line import Line2DCandidate, load_or_mark_line_manually
from anti_glare.mapping.screen import save_screen_config
from anti_glare.unification.solver import solve_unified_transform
from anti_glare.unification.stereo_line import reconstruct_stereo_line
from anti_glare.utils.time_sync import match_timestamps

LOGGER = logging.getLogger(__name__)

SIDE_ROLES = {
    "face": ["face_left", "face_right"],
    "light": ["light_left", "light_right"],
}


def load_simple_workflow_config(path: str | Path) -> dict[str, Any]:
    cfg = load_yaml(path)
    if not cfg:
        raise ValueError(f"Workflow config is empty: {path}")
    return cfg


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _require_side(side: str) -> str:
    normalized = side.lower()
    if normalized not in SIDE_ROLES:
        raise ValueError(f"Unsupported side '{side}'. Expected one of: {sorted(SIDE_ROLES)}")
    return normalized


def _resolve_path(cfg: dict[str, Any], dotted_key: str, default: str) -> Path:
    current: Any = cfg
    for key in dotted_key.split("."):
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            current = default
            break
    value = str(current)
    return Path(value)


def _data_root(cfg: dict[str, Any]) -> Path:
    return _resolve_path(cfg, "paths.data_root", "data/simple")


def _camera_config_path(cfg: dict[str, Any]) -> Path:
    return _resolve_path(cfg, "paths.camera_config", "configs/cameras.yaml")


def _pattern_config_path(cfg: dict[str, Any]) -> Path:
    return _resolve_path(cfg, "paths.pattern_config", "configs/chessboard.example.yaml")


def _screen_config_path(cfg: dict[str, Any]) -> Path:
    return _resolve_path(cfg, "paths.screen_config", "configs/screen.example.yaml")


def _runtime_config_path(cfg: dict[str, Any]) -> Path:
    return _resolve_path(cfg, "paths.runtime_config", "configs/runtime.example.yaml")


def _pattern_block(cfg: dict[str, Any]) -> dict[str, Any]:
    pattern_yaml = load_yaml(_pattern_config_path(cfg))
    block = pattern_yaml.get("pattern", pattern_yaml)
    if not isinstance(block, dict):
        raise ValueError("Pattern config must be a mapping.")
    return block


def _board_root(cfg: dict[str, Any], side: str) -> Path:
    return _data_root(cfg) / "recordings" / "board" / side


def _unified_root(cfg: dict[str, Any], label: str) -> Path:
    return _data_root(cfg) / "recordings" / "unified" / label


def _prepared_root(cfg: dict[str, Any]) -> Path:
    return _data_root(cfg) / "prepared"


def _calib_root(cfg: dict[str, Any]) -> Path:
    return _data_root(cfg) / "calib"


def _face_stereo_yaml_path(cfg: dict[str, Any]) -> Path:
    return _resolve_path(
        cfg,
        "paths.face_stereo_yaml",
        str(_calib_root(cfg) / "face" / "face_pair_extrinsic.yaml"),
    )


def _light_stereo_yaml_path(cfg: dict[str, Any]) -> Path:
    return _resolve_path(
        cfg,
        "paths.light_stereo_yaml",
        str(_calib_root(cfg) / "light" / "light_pair_extrinsic.yaml"),
    )


def _unified_yaml_path(cfg: dict[str, Any]) -> Path:
    return _resolve_path(
        cfg,
        "paths.unified_yaml",
        str(_data_root(cfg) / "unified" / "unified_transform.yaml"),
    )


def _side_stereo_yaml_path(cfg: dict[str, Any], side: str) -> Path:
    normalized_side = _require_side(side)
    if normalized_side == "face":
        return _face_stereo_yaml_path(cfg)
    return _light_stereo_yaml_path(cfg)


def _display_path(path: Path) -> str:
    return str(path if path.is_absolute() else (Path.cwd() / path).resolve())


def _ensure_existing_paths(path_map: dict[str, Path], required_keys: list[str] | tuple[str, ...] | None = None) -> None:
    required = list(required_keys or path_map.keys())
    missing = [(key, path_map[key]) for key in required if key in path_map and not path_map[key].exists()]
    if not missing:
        return
    lines = ["Missing required file(s):"]
    for key, path in missing:
        lines.append(f"  - {key}: {_display_path(path)}")
    raise FileNotFoundError("\n".join(lines))


def resolve_workflow_runtime_paths(workflow_config_path: str | Path) -> dict[str, Path]:
    cfg = load_simple_workflow_config(workflow_config_path)
    return {
        "camera_config": _camera_config_path(cfg),
        "face_stereo": _face_stereo_yaml_path(cfg),
        "light_stereo": _light_stereo_yaml_path(cfg),
        "unified": _unified_yaml_path(cfg),
        "screen_config": _screen_config_path(cfg),
        "runtime_config": _runtime_config_path(cfg),
    }


def _apply_side_capture_override(camera_cfg: dict[str, Any], side: str,
                                 exposure: float | None = None,
                                 gain: float | None = None,
                                 backlight: float | None = None) -> dict[str, Any]:
    updated = copy.deepcopy(camera_cfg)
    for role in SIDE_ROLES[side]:
        device_cfg = updated["devices"][role]
        overrides = dict(device_cfg.get("capture_overrides", {}))
        if exposure is not None:
            overrides["exposure"] = float(exposure)
        if gain is not None:
            overrides["gain"] = float(gain)
        if backlight is not None:
            overrides["backlight"] = float(backlight)
        if overrides:
            device_cfg["capture_overrides"] = overrides
    return updated


def _apply_unified_capture_override(camera_cfg: dict[str, Any],
                                    face_exposure: float | None = None,
                                    light_exposure: float | None = None,
                                    face_gain: float | None = None,
                                    light_gain: float | None = None,
                                    face_backlight: float | None = None,
                                    light_backlight: float | None = None) -> dict[str, Any]:
    updated = copy.deepcopy(camera_cfg)
    for role in SIDE_ROLES["face"]:
        overrides = dict(updated["devices"][role].get("capture_overrides", {}))
        if face_exposure is not None:
            overrides["exposure"] = float(face_exposure)
        if face_gain is not None:
            overrides["gain"] = float(face_gain)
        if face_backlight is not None:
            overrides["backlight"] = float(face_backlight)
        if overrides:
            updated["devices"][role]["capture_overrides"] = overrides
    for role in SIDE_ROLES["light"]:
        overrides = dict(updated["devices"][role].get("capture_overrides", {}))
        if light_exposure is not None:
            overrides["exposure"] = float(light_exposure)
        if light_gain is not None:
            overrides["gain"] = float(light_gain)
        if light_backlight is not None:
            overrides["backlight"] = float(light_backlight)
        if overrides:
            updated["devices"][role]["capture_overrides"] = overrides
    return updated


def _session_metadata_path(session_dir: Path) -> Path:
    return session_dir / "session.yaml"


def _load_session_metadata(session_dir: Path) -> dict[str, Any]:
    metadata_path = _session_metadata_path(session_dir)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing session metadata: {metadata_path}")
    return load_yaml(metadata_path)


def _list_session_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted([path for path in root.iterdir() if path.is_dir()], key=lambda item: item.name)


def _latest_session_dir(root: Path) -> Path:
    sessions = _list_session_dirs(root)
    if not sessions:
        raise FileNotFoundError(f"No sessions found under {root}")
    return sessions[-1]


def _resolve_optional_timeout(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _count_saved_images(image_dir: Path) -> int:
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sum(1 for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in extensions)


def _session_image_dirs(session_meta: dict[str, Any], roles: list[str]) -> dict[str, Path]:
    images = session_meta.get("images", {})
    if not isinstance(images, dict):
        raise RuntimeError("Session metadata does not contain image directories.")
    missing = [role for role in roles if role not in images]
    if missing:
        raise RuntimeError(f"Session metadata is missing image directories for roles: {missing}")
    return {role: Path(str(images[role])) for role in roles}


def _session_timestamp_files(session_meta: dict[str, Any], roles: list[str]) -> dict[str, Path | None]:
    files = session_meta.get("timestamp_files", {})
    if not isinstance(files, dict):
        return {role: None for role in roles}
    return {role: Path(str(files[role])) if role in files else None for role in roles}


def _write_line_yaml(
    output_path: Path,
    label: str,
    side: str,
    session_dir: Path,
    stereo_yaml: Path,
    left_role: str,
    right_role: str,
    left_image: Path,
    right_image: Path,
    left_candidate: Line2DCandidate,
    right_candidate: Line2DCandidate,
    line_data: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "label": label,
        "side": side,
        "source": "line_image_capture",
        "session_dir": str(session_dir),
        "stereo_yaml": str(stereo_yaml),
        "images": {
            "left_role": left_role,
            "right_role": right_role,
            "left_path": str(left_image),
            "right_path": str(right_image),
        },
        "selection": {
            "mode": "manual_marking",
            "left": left_candidate.to_dict(),
            "right": right_candidate.to_dict(),
        },
        "line": {
            "origin": line_data["origin"],
            "direction": line_data["direction"],
            "points": line_data["points"],
            "sample_extent_m": float(line_data["sample_extent_m"]),
            "rms_distance": 0.0,
            "max_distance": 0.0,
        },
    }
    save_yaml(output_path, payload)
    return payload


def _load_cached_line_selection(path: Path, session_dir: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data = load_yaml(path)
    if str(data.get("session_dir", "")) != str(session_dir):
        return None
    return data


def _reconstruct_unified_line_from_images(
    label: str,
    side: str,
    session_dir: Path,
    image_paths: dict[str, Path],
    stereo_yaml: Path,
    output_root: Path,
    sample_extent_m: float,
) -> dict[str, Any]:
    roles = SIDE_ROLES[side]
    selection_path = output_root / f"{side}_selection.yaml"
    cached = _load_cached_line_selection(selection_path, session_dir)
    left_cached = cached.get("left") if isinstance(cached, dict) else None
    right_cached = cached.get("right") if isinstance(cached, dict) else None

    left_title = [
        f"{label} / {roles[0]}",
        "Use the mouse to mark the visible black line",
    ]
    right_title = [
        f"{label} / {roles[1]}",
        "Use the mouse to mark the visible black line",
    ]
    left_candidate = load_or_mark_line_manually(
        image_paths[roles[0]],
        cached_selection=left_cached,
        window_name=f"line_select_{label}_{roles[0]}",
        title_lines=left_title,
    )
    right_candidate = load_or_mark_line_manually(
        image_paths[roles[1]],
        cached_selection=right_cached,
        window_name=f"line_select_{label}_{roles[1]}",
        title_lines=right_title,
    )
    selection_report = {
        "label": label,
        "side": side,
        "session_dir": str(session_dir),
        "mode": "manual_marking",
        "left": left_candidate.to_dict(),
        "right": right_candidate.to_dict(),
    }
    save_yaml(selection_path, selection_report)

    line_data = reconstruct_stereo_line(
        stereo_yaml_path=stereo_yaml,
        left_segment=left_candidate,
        right_segment=right_candidate,
        sample_extent_m=sample_extent_m,
    )
    line_yaml_path = output_root / f"{side}_line.yaml"
    line_yaml = _write_line_yaml(
        output_path=line_yaml_path,
        label=label,
        side=side,
        session_dir=session_dir,
        stereo_yaml=stereo_yaml,
        left_role=roles[0],
        right_role=roles[1],
        left_image=image_paths[roles[0]],
        right_image=image_paths[roles[1]],
        left_candidate=left_candidate,
        right_candidate=right_candidate,
        line_data=line_data,
    )
    return {
        "side": side,
        "line_yaml": str(line_yaml_path),
        "selection_yaml": str(selection_path),
        "line": line_yaml["line"],
        "selection": line_yaml["selection"],
    }


def quick_bind(workflow_config_path: str | Path) -> Path:
    cfg = load_simple_workflow_config(workflow_config_path)
    camera_path = _camera_config_path(cfg)
    from anti_glare.capture.binding import run_binding_wizard

    run_binding_wizard(
        output_path=camera_path,
        max_devices=int(cfg.get("binding", {}).get("max_devices", 12)),
        backend=str(cfg.get("binding", {}).get("backend", "dshow")),
    )
    return camera_path


def quick_preview(workflow_config_path: str | Path) -> None:
    cfg = load_simple_workflow_config(workflow_config_path)
    preview_bound_cameras(_camera_config_path(cfg))


def quick_record_board(workflow_config_path: str | Path, side: str,
                       session_name: str | None = None,
                       duration_s: float | None = None,
                       exposure: float | None = None,
                       backlight: float | None = None,
                       gain: float | None = None) -> Path:
    cfg = load_simple_workflow_config(workflow_config_path)
    normalized_side = _require_side(side)
    camera_cfg = load_yaml(_camera_config_path(cfg))
    defaults = cfg.get("exposure_defaults", {}).get("board", {})
    if exposure is None:
        default_value = defaults.get(normalized_side)
        exposure = None if default_value is None else float(default_value)
    gain_defaults = cfg.get("gain_defaults", {}).get("board", {})
    if gain is None:
        default_gain = gain_defaults.get(normalized_side)
        gain = None if default_gain is None else float(default_gain)
    camera_cfg = _apply_side_capture_override(
        camera_cfg,
        normalized_side,
        exposure=exposure,
        gain=gain,
        backlight=backlight,
    )

    session_dir = _board_root(cfg, normalized_side) / (session_name or _now_tag())
    timeout_s = _resolve_optional_timeout(
        duration_s if duration_s is not None else cfg.get("recording", {}).get("board_duration_s")
    )
    pattern = _pattern_block(cfg)
    overlay_lines = [
        f"board capture: {normalized_side}",
        f"pattern inner={pattern.get('inner_corners_x')}x{pattern.get('inner_corners_y')}",
        "Adjust the chessboard pose, then press c to save one synchronized image set",
    ]
    capture_info = capture_synchronized_stills(
        camera_cfg=camera_cfg,
        roles=SIDE_ROLES[normalized_side],
        output_dir=session_dir,
        overlay_lines=overlay_lines,
        timeout_s=timeout_s,
    )
    if int(capture_info.get("num_shots", 0)) <= 0:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise RuntimeError("No chessboard images were captured. Session was discarded.")
    metadata = {
        "type": "board_capture_images",
        "side": normalized_side,
        "roles": SIDE_ROLES[normalized_side],
        "created_at": session_dir.name,
        "timeout_s": timeout_s,
        "pattern": pattern,
        "exposure": exposure,
        "backlight": backlight,
        "gain": gain,
        **capture_info,
    }
    save_yaml(_session_metadata_path(session_dir), metadata)
    LOGGER.info("Captured board still session for %s at %s", normalized_side, session_dir)
    return session_dir


def quick_record_unified(workflow_config_path: str | Path, label: str,
                         session_name: str | None = None,
                         duration_s: float | None = None,
                         face_exposure: float | None = None,
                         light_exposure: float | None = None,
                         face_backlight: float | None = None,
                         light_backlight: float | None = None,
                         face_gain: float | None = None,
                         light_gain: float | None = None) -> Path:
    cfg = load_simple_workflow_config(workflow_config_path)
    camera_cfg = load_yaml(_camera_config_path(cfg))
    exposure_defaults = cfg.get("exposure_defaults", {}).get("unified", {})
    gain_defaults = cfg.get("gain_defaults", {}).get("unified", {})
    if face_exposure is None:
        default_value = exposure_defaults.get("face")
        face_exposure = None if default_value is None else float(default_value)
    if light_exposure is None:
        default_value = exposure_defaults.get("light")
        light_exposure = None if default_value is None else float(default_value)
    if face_gain is None:
        default_value = gain_defaults.get("face")
        face_gain = None if default_value is None else float(default_value)
    if light_gain is None:
        default_value = gain_defaults.get("light")
        light_gain = None if default_value is None else float(default_value)

    camera_cfg = _apply_unified_capture_override(
        camera_cfg,
        face_exposure=face_exposure,
        light_exposure=light_exposure,
        face_backlight=face_backlight,
        light_backlight=light_backlight,
        face_gain=face_gain,
        light_gain=light_gain,
    )
    session_dir = _unified_root(cfg, label) / (session_name or _now_tag())
    timeout_s = _resolve_optional_timeout(
        duration_s if duration_s is not None else cfg.get("recording", {}).get("unified_duration_s")
    )
    overlay_lines = [
        f"line label: {label}",
        "Place one black rope/line in view of all four cameras",
        "Press c once to capture the synchronized line images",
    ]
    capture_info = capture_synchronized_stills(
        camera_cfg=camera_cfg,
        roles=ROLE_ORDER,
        output_dir=session_dir,
        overlay_lines=overlay_lines,
        timeout_s=timeout_s,
        max_shots=1,
        auto_finish_after_capture=True,
    )
    if int(capture_info.get("num_shots", 0)) <= 0:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise RuntimeError("No unified black-line images were captured. Session was discarded.")
    metadata = {
        "type": "unified_line_capture_images",
        "label": label,
        "roles": ROLE_ORDER,
        "created_at": session_dir.name,
        "timeout_s": timeout_s,
        "face_exposure": face_exposure,
        "light_exposure": light_exposure,
        "face_backlight": face_backlight,
        "light_backlight": light_backlight,
        "face_gain": face_gain,
        "light_gain": light_gain,
        **capture_info,
    }
    save_yaml(_session_metadata_path(session_dir), metadata)
    LOGGER.info("Captured unified line still session '%s' at %s", label, session_dir)
    return session_dir


def _timestamp_arrays(session_dir: Path) -> dict[str, np.ndarray]:
    timestamps_path = session_dir / "timestamps.npz"
    if not timestamps_path.exists():
        return {}
    data = np.load(str(timestamps_path))
    return {key: np.asarray(data[key], dtype=np.float64) for key in data.files}


def _video_properties(video_path: Path) -> tuple[int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps and fps > 1e-6 else 30.0
    finally:
        cap.release()
    return frame_count, float(fps)


def _read_frame_at(video_path: Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame {frame_index} from {video_path}")
        return frame
    finally:
        cap.release()


def _sample_positions(total: int, stride: int, max_items: int) -> list[int]:
    stride = max(1, int(stride))
    max_items = max(1, int(max_items))
    selected = list(range(0, total, stride))
    return selected[:max_items]


def _extract_mono_frames_for_role(video_path: Path, timestamps: np.ndarray | None,
                                  output_dir: Path, stride: int, max_frames: int) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_file in output_dir.glob("*"):
        if old_file.is_file():
            old_file.unlink()
    frame_count, fps = _video_properties(video_path)
    if frame_count <= 0 and timestamps is not None:
        frame_count = len(timestamps)
    selected_indices = _sample_positions(frame_count, stride, max_frames)
    saved_timestamps: list[float] = []
    for out_idx, frame_index in enumerate(selected_indices):
        stem = f"frame_{out_idx:04d}.png"
        cv2.imwrite(str(output_dir / stem), _read_frame_at(video_path, frame_index))
        if timestamps is not None and len(timestamps) > frame_index:
            saved_timestamps.append(float(timestamps[frame_index]))
        else:
            saved_timestamps.append(float(frame_index / fps))
    np.save(output_dir / "timestamps.npy", np.asarray(saved_timestamps, dtype=np.float64))
    return {
        "images_dir": str(output_dir),
        "num_frames": len(selected_indices),
    }


def _extract_stereo_pairs(session_dir: Path, left_role: str, right_role: str, output_dir: Path,
                          stride: int, max_pairs: int, max_delta_s: float) -> dict[str, Any]:
    output_left = output_dir / left_role
    output_right = output_dir / right_role
    output_left.mkdir(parents=True, exist_ok=True)
    output_right.mkdir(parents=True, exist_ok=True)
    for old_file in output_left.glob("*"):
        if old_file.is_file():
            old_file.unlink()
    for old_file in output_right.glob("*"):
        if old_file.is_file():
            old_file.unlink()

    metadata = _load_session_metadata(session_dir)
    timestamps_map = _timestamp_arrays(session_dir)
    left_video = Path(metadata["videos"][left_role])
    right_video = Path(metadata["videos"][right_role])
    left_count, left_fps = _video_properties(left_video)
    right_count, right_fps = _video_properties(right_video)
    if left_count <= 0 and left_role in timestamps_map:
        left_count = len(timestamps_map[left_role])
    if right_count <= 0 and right_role in timestamps_map:
        right_count = len(timestamps_map[right_role])
    left_timestamps = timestamps_map.get(left_role, np.asarray([idx / left_fps for idx in range(left_count)], dtype=np.float64))
    right_timestamps = timestamps_map.get(right_role, np.asarray([idx / right_fps for idx in range(right_count)], dtype=np.float64))
    matches = match_timestamps(left_timestamps, right_timestamps, max_delta_s=max_delta_s)
    if not matches:
        raise RuntimeError(f"No stereo frame pairs matched in session {session_dir}")
    selected_matches = matches[::max(1, int(stride))][:max(1, int(max_pairs))]

    saved_left_ts: list[float] = []
    saved_right_ts: list[float] = []
    deltas: list[float] = []
    for pair_idx, (left_index, right_index, delta_s) in enumerate(selected_matches):
        stem = f"pair_{pair_idx:04d}.png"
        cv2.imwrite(str(output_left / stem), _read_frame_at(left_video, left_index))
        cv2.imwrite(str(output_right / stem), _read_frame_at(right_video, right_index))
        saved_left_ts.append(float(left_timestamps[left_index]))
        saved_right_ts.append(float(right_timestamps[right_index]))
        deltas.append(float(delta_s))
    np.save(output_left / "timestamps.npy", np.asarray(saved_left_ts, dtype=np.float64))
    np.save(output_right / "timestamps.npy", np.asarray(saved_right_ts, dtype=np.float64))
    return {
        "left_dir": str(output_left),
        "right_dir": str(output_right),
        "num_pairs": len(selected_matches),
        "mean_delta_s": float(np.mean(deltas)) if deltas else 0.0,
        "max_delta_s": float(np.max(deltas)) if deltas else 0.0,
    }


def _board_session_dir(cfg: dict[str, Any], side: str, session_name: str | None) -> Path:
    root = _board_root(cfg, side)
    if session_name:
        session_dir = root / session_name
        if not session_dir.exists():
            raise FileNotFoundError(f"Board session not found: {session_dir}")
        return session_dir
    return _latest_session_dir(root)


def _latest_label_session_dir(cfg: dict[str, Any], label: str) -> Path:
    return _latest_session_dir(_unified_root(cfg, label))


def quick_calibrate_mono(workflow_config_path: str | Path, side: str,
                         session_name: str | None = None) -> dict[str, Any]:
    cfg = load_simple_workflow_config(workflow_config_path)
    normalized_side = _require_side(side)
    session_dir = _board_session_dir(cfg, normalized_side, session_name)
    session_meta = _load_session_metadata(session_dir)
    timestamps_map = _timestamp_arrays(session_dir)
    roles = SIDE_ROLES[normalized_side]
    prepared_root = _prepared_root(cfg) / "mono" / normalized_side / session_dir.name
    sampling = cfg.get("sampling", {})
    stride = int(sampling.get("mono_stride", 15))
    max_frames = int(sampling.get("mono_max_frames_per_camera", 40))
    pattern = _pattern_block(cfg)

    results: dict[str, Any] = {"session_dir": str(session_dir), "cameras": {}}
    calib_root = _calib_root(cfg) / normalized_side
    failures_root = calib_root / "failures"
    reports_root = calib_root / "reports"
    calib_root.mkdir(parents=True, exist_ok=True)

    for role in roles:
        if session_meta.get("type") == "board_capture_images":
            image_dir = _session_image_dirs(session_meta, roles)[role]
            extracted = {
                "images_dir": str(image_dir),
                "num_frames": _count_saved_images(image_dir),
            }
        else:
            video_path = Path(session_meta["videos"][role])
            extracted = _extract_mono_frames_for_role(
                video_path=video_path,
                timestamps=timestamps_map.get(role),
                output_dir=prepared_root / role,
                stride=stride,
                max_frames=max_frames,
            )
        output_yaml = calib_root / f"{role}_intrinsic.yaml"
        report_yaml = reports_root / f"{role}_report.yaml"
        failures_dir = failures_root / role
        calibrate_mono_camera(
            camera_name=role,
            image_dir=extracted["images_dir"],
            pattern_cfg=pattern,
            output_path=output_yaml,
            report_path=report_yaml,
            failures_dir=failures_dir,
        )
        results["cameras"][role] = {
            **extracted,
            "output_yaml": str(output_yaml),
            "report_yaml": str(report_yaml),
            "failures_dir": str(failures_dir),
        }
    return results


def quick_calibrate_stereo(workflow_config_path: str | Path, side: str,
                           session_name: str | None = None) -> dict[str, Any]:
    cfg = load_simple_workflow_config(workflow_config_path)
    normalized_side = _require_side(side)
    session_dir = _board_session_dir(cfg, normalized_side, session_name)
    roles = SIDE_ROLES[normalized_side]
    prepared_root = _prepared_root(cfg) / "stereo" / normalized_side / session_dir.name
    sampling = cfg.get("sampling", {})
    pattern = _pattern_block(cfg)
    calib_root = _calib_root(cfg) / normalized_side
    output_yaml = _side_stereo_yaml_path(cfg, normalized_side)
    output_maps = output_yaml.with_name(f"{output_yaml.stem.replace('_extrinsic', '')}_rectify_maps.npz")
    report_yaml = calib_root / "reports" / f"{normalized_side}_pair_report.yaml"
    preview_path = calib_root / "reports" / f"{normalized_side}_pair_rectified_preview.png"
    if _load_session_metadata(session_dir).get("type") == "board_capture_images":
        session_meta = _load_session_metadata(session_dir)
        image_dirs = _session_image_dirs(session_meta, roles)
        timestamp_files = _session_timestamp_files(session_meta, roles)
        stereo_result = calibrate_stereo_pair(
            pair_name=f"{normalized_side}_pair",
            left_dir=image_dirs[roles[0]],
            right_dir=image_dirs[roles[1]],
            left_intrinsic_path=calib_root / f"{roles[0]}_intrinsic.yaml",
            right_intrinsic_path=calib_root / f"{roles[1]}_intrinsic.yaml",
            pattern_cfg=pattern,
            output_yaml=output_yaml,
            output_maps=output_maps,
            report_yaml=report_yaml,
            preview_image_path=preview_path,
            left_timestamps=timestamp_files.get(roles[0]),
            right_timestamps=timestamp_files.get(roles[1]),
            max_delta_s=float(sampling.get("stereo_max_delta_s", 0.04)),
        )
        pair_info = {
            "left_dir": str(image_dirs[roles[0]]),
            "right_dir": str(image_dirs[roles[1]]),
            "num_pairs": int(stereo_result.get("valid_pairs", 0)),
            "mean_delta_s": float(stereo_result.get("sync_stats", {}).get("mean_delta_s", 0.0)),
            "max_delta_s": float(stereo_result.get("sync_stats", {}).get("max_delta_s", 0.0)),
        }
    else:
        pair_info = _extract_stereo_pairs(
            session_dir=session_dir,
            left_role=roles[0],
            right_role=roles[1],
            output_dir=prepared_root,
            stride=int(sampling.get("stereo_stride", 15)),
            max_pairs=int(sampling.get("stereo_max_pairs", 40)),
            max_delta_s=float(sampling.get("stereo_max_delta_s", 0.04)),
        )
        calibrate_stereo_pair(
            pair_name=f"{normalized_side}_pair",
            left_dir=pair_info["left_dir"],
            right_dir=pair_info["right_dir"],
            left_intrinsic_path=calib_root / f"{roles[0]}_intrinsic.yaml",
            right_intrinsic_path=calib_root / f"{roles[1]}_intrinsic.yaml",
            pattern_cfg=pattern,
            output_yaml=output_yaml,
            output_maps=output_maps,
            report_yaml=report_yaml,
            preview_image_path=preview_path,
        )
    return {
        "session_dir": str(session_dir),
        **pair_info,
        "output_yaml": str(output_yaml),
        "output_maps": str(output_maps),
        "report_yaml": str(report_yaml),
        "preview_path": str(preview_path),
    }


def quick_calibrate_side(workflow_config_path: str | Path, side: str,
                         session_name: str | None = None) -> dict[str, Any]:
    mono = quick_calibrate_mono(workflow_config_path, side, session_name=session_name)
    stereo = quick_calibrate_stereo(workflow_config_path, side, session_name=session_name)
    return {"mono": mono, "stereo": stereo}


def _available_unified_labels(cfg: dict[str, Any]) -> list[str]:
    root = _data_root(cfg) / "recordings" / "unified"
    if not root.exists():
        return []
    labels: list[str] = []
    for label_root in sorted(path for path in root.iterdir() if path.is_dir()):
        sessions = _list_session_dirs(label_root)
        if not sessions:
            continue
        metadata_path = _session_metadata_path(sessions[-1])
        if metadata_path.exists():
            metadata = load_yaml(metadata_path)
            if metadata.get("type") not in {"unified_line_capture_images", "unified_line_capture"}:
                continue
        labels.append(label_root.name)
    return labels


def quick_unify(workflow_config_path: str | Path, labels: list[str] | None = None,
                preview: bool = False) -> dict[str, Any]:
    cfg = load_simple_workflow_config(workflow_config_path)
    selected_labels = labels or _available_unified_labels(cfg)
    if not selected_labels:
        raise FileNotFoundError("No unified recordings found. Please record at least one unified sequence first.")

    face_stereo_yaml = _face_stereo_yaml_path(cfg)
    light_stereo_yaml = _light_stereo_yaml_path(cfg)
    if not face_stereo_yaml.exists() or not light_stereo_yaml.exists():
        raise FileNotFoundError("Missing face/light stereo calibration YAML. Run quick stereo calibration first.")

    recon_root = _data_root(cfg) / "unified" / "recon"
    recon_root.mkdir(parents=True, exist_ok=True)
    line_pairs: list[dict[str, Any]] = []
    group_reports: list[dict[str, Any]] = []
    sample_extent_m = float(cfg.get("unified", {}).get("line_sample_extent_m", 0.5))

    for label in selected_labels:
        session_dir = _latest_label_session_dir(cfg, label)
        session_meta = _load_session_metadata(session_dir)
        if session_meta.get("type") != "unified_line_capture_images":
            raise RuntimeError(
                f"Unified label '{label}' uses old recording metadata ({session_meta.get('type')}). "
                "Please re-capture it with the current image-based black-line workflow."
            )
        image_dirs = _session_image_dirs(session_meta, ROLE_ORDER)
        image_paths: dict[str, Path] = {}
        for role in ROLE_ORDER:
            role_dir = image_dirs[role]
            image_files = sorted(path for path in role_dir.iterdir() if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
            if not image_files:
                raise FileNotFoundError(f"No captured images found for role '{role}' in {role_dir}")
            image_paths[role] = image_files[-1]

        label_root = recon_root / label
        label_root.mkdir(parents=True, exist_ok=True)
        face_report = _reconstruct_unified_line_from_images(
            label=label,
            side="face",
            session_dir=session_dir,
            image_paths=image_paths,
            stereo_yaml=face_stereo_yaml,
            output_root=label_root,
            sample_extent_m=sample_extent_m,
        )
        light_report = _reconstruct_unified_line_from_images(
            label=label,
            side="light",
            session_dir=session_dir,
            image_paths=image_paths,
            stereo_yaml=light_stereo_yaml,
            output_root=label_root,
            sample_extent_m=sample_extent_m,
        )

        line_pairs.append(
            {
                "label": label,
                "face_line_yaml": face_report["line_yaml"],
                "light_line_yaml": light_report["line_yaml"],
            }
        )
        group_reports.append(
            {
                "label": label,
                "session_dir": str(session_dir),
                "face_report": face_report,
                "light_report": light_report,
            }
        )

    default_origin_mode = "primary_line_centroid"
    unified_cfg = {
        "world_frame": str(cfg.get("unified", {}).get("world_frame", "light_line_world_frame")),
        "observability": {
            "min_line_pairs": int(cfg.get("unified", {}).get("min_line_pairs", 2)),
            "min_points_per_line": int(cfg.get("unified", {}).get("min_points_per_line", 3)),
            "min_nonparallel_angle_deg": float(cfg.get("unified", {}).get("min_nonparallel_angle_deg", 5.0)),
        },
        "optimization": {
            "direction_weight": float(cfg.get("unified", {}).get("direction_weight", 1.0)),
            "line_distance_weight": float(cfg.get("unified", {}).get("line_distance_weight", 1.0)),
        },
        "frame_definition": {
            "primary_line_label": str(cfg.get("unified", {}).get("primary_line_label", selected_labels[0])),
            "secondary_line_label": str(
                cfg.get("unified", {}).get(
                    "secondary_line_label",
                    selected_labels[1] if len(selected_labels) > 1 else selected_labels[0],
                )
            ),
            "origin_mode": str(cfg.get("unified", {}).get("origin_mode", default_origin_mode)),
            "up_hint_light_local": cfg.get("unified", {}).get("up_hint_light_local", [0.0, -1.0, 0.0]),
        },
        "line_pairs": line_pairs,
    }
    generated_cfg_path = _data_root(cfg) / "unified" / "generated_unified_config.yaml"
    output_yaml = _unified_yaml_path(cfg)
    generated_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    save_yaml(generated_cfg_path, unified_cfg)
    result = solve_unified_transform(generated_cfg_path, output_yaml)
    result["generated_config"] = str(generated_cfg_path)
    result["sequence_reports"] = group_reports
    return result


def quick_run_live(
    workflow_config_path: str | Path,
    face_exposure: float | None = None,
    light_exposure: float | None = None,
    face_backlight: float | None = None,
    light_backlight: float | None = None,
    display_override: dict[str, Any] | None = None,
) -> dict[str, str]:
    paths = resolve_workflow_runtime_paths(workflow_config_path)
    _ensure_existing_paths(
        paths,
        required_keys=["camera_config", "face_stereo", "light_stereo", "unified", "screen_config", "runtime_config"],
    )
    from anti_glare.pipelines.runtime import run_tracking_pipeline

    camera_cfg = load_yaml(paths["camera_config"])
    if any(value is not None for value in (face_exposure, light_exposure, face_backlight, light_backlight)):
        camera_cfg = _apply_unified_capture_override(
            camera_cfg,
            face_exposure=face_exposure,
            light_exposure=light_exposure,
            face_backlight=face_backlight,
            light_backlight=light_backlight,
        )
    runtime_cfg = load_yaml(paths["runtime_config"])
    if display_override:
        runtime_cfg = copy.deepcopy(runtime_cfg)
        runtime_cfg["display_override"] = {**runtime_cfg.get("display_override", {}), **display_override}
    sources = open_sources_from_camera_config(camera_cfg)
    run_tracking_pipeline(
        sources=sources,
        face_stereo_yaml=paths["face_stereo"],
        light_stereo_yaml=paths["light_stereo"],
        unified_yaml=paths["unified"],
        screen_yaml=paths["screen_config"],
        runtime_cfg=runtime_cfg,
    )
    return {key: str(value) for key, value in paths.items()}


def quick_run_live_test(
    workflow_config_path: str | Path,
    screen_zoom: float = 2.0,
    face_exposure: float | None = None,
    light_exposure: float | None = None,
    face_backlight: float | None = None,
    light_backlight: float | None = None,
) -> dict[str, str]:
    zoom = max(0.05, float(screen_zoom))
    return quick_run_live(
        workflow_config_path=workflow_config_path,
        face_exposure=face_exposure,
        light_exposure=light_exposure,
        face_backlight=face_backlight,
        light_backlight=light_backlight,
        display_override={
            "debug_visualization": True,
            "test_screen_centered": True,
            "test_screen_zoom": zoom,
            "screen_adjustment_enabled": True,
            "screen_adjustment_step_m": 0.005,
        },
    )


def quick_demo_recording(workflow_config_path: str | Path, video_dir: str | Path) -> dict[str, str]:
    paths = resolve_workflow_runtime_paths(workflow_config_path)
    _ensure_existing_paths(
        paths,
        required_keys=["face_stereo", "light_stereo", "unified", "screen_config", "runtime_config"],
    )
    video_root = Path(video_dir)
    video_map = {role: video_root / f"{role}.avi" for role in ROLE_ORDER}
    _ensure_existing_paths(video_map)

    from anti_glare.capture.sources import open_sources_from_video_map
    from anti_glare.pipelines.runtime import run_tracking_pipeline

    runtime_cfg = load_yaml(paths["runtime_config"])
    timestamps_path = video_root / "timestamps.npz"
    timestamp_map = load_timestamps_npz(timestamps_path) if timestamps_path.exists() else None
    sources = open_sources_from_video_map(
        {role: str(path) for role, path in video_map.items()},
        timestamp_map=timestamp_map,
    )
    run_tracking_pipeline(
        sources=sources,
        face_stereo_yaml=paths["face_stereo"],
        light_stereo_yaml=paths["light_stereo"],
        unified_yaml=paths["unified"],
        screen_yaml=paths["screen_config"],
        runtime_cfg=runtime_cfg,
    )
    return {
        **{key: str(value) for key, value in paths.items()},
        "video_dir": str(video_root),
        "timestamps_npz": str(timestamps_path) if timestamps_path.exists() else "",
    }


def quick_set_screen_config(
    workflow_config_path: str | Path,
    width_px: int,
    height_px: int,
    C0: np.ndarray,
    C1: np.ndarray,
    C2: np.ndarray,
    C3: np.ndarray,
    monitor_index: int | None = None,
    spot_radius_px: float | None = None,
    edge_softness_px: float | None = None,
    invert_y: bool | None = None,
    debug_visualization: bool | None = None,
) -> dict[str, Any]:
    cfg = load_simple_workflow_config(workflow_config_path)
    output_path = _screen_config_path(cfg)
    display_cfg: dict[str, Any] = {}
    if monitor_index is not None:
        display_cfg["monitor_index"] = int(monitor_index)
    if spot_radius_px is not None:
        display_cfg["spot_radius_px"] = float(spot_radius_px)
    if edge_softness_px is not None:
        display_cfg["edge_softness_px"] = float(edge_softness_px)
    if invert_y is not None:
        display_cfg["invert_y"] = bool(invert_y)
    if debug_visualization is not None:
        display_cfg["debug_visualization"] = bool(debug_visualization)
    return save_screen_config(
        output_path=output_path,
        width_px=width_px,
        height_px=height_px,
        C0=C0,
        C1=C1,
        C2=C2,
        C3=C3,
        display_cfg=display_cfg,
    )
