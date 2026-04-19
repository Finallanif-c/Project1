from __future__ import annotations

from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from anti_glare.config_io import load_yaml, save_yaml
from anti_glare.types import LineCorrespondence, LineFit, Transform
from anti_glare.unification.observability import check_observability
from anti_glare.utils.geometry import fit_line_3d, matrix_to_rotvec, normalize, point_line_distance, rotvec_to_matrix, rms


def _load_sequence(path: str | Path) -> dict[str, np.ndarray]:
    data = np.load(str(path))
    return {key: data[key] for key in data.files}


def _filter_valid_points(sequence: dict[str, np.ndarray]) -> np.ndarray:
    points = np.asarray(sequence["points_3d"], dtype=np.float64)
    success = np.asarray(sequence.get("success", np.ones(len(points), dtype=bool)), dtype=bool)
    finite = np.all(np.isfinite(points), axis=1)
    return points[success & finite]


def _line_direction_from_order(points: np.ndarray, fitted_direction: np.ndarray) -> np.ndarray:
    if len(points) < 2:
        return fitted_direction
    travel = np.asarray(points[-1] - points[0], dtype=np.float64)
    if np.linalg.norm(travel) <= 1e-9:
        return fitted_direction
    return fitted_direction if float(np.dot(travel, fitted_direction)) >= 0.0 else -fitted_direction


def _project_point_to_line(point: np.ndarray, line_origin: np.ndarray, line_direction: np.ndarray) -> np.ndarray:
    direction = normalize(line_direction)
    return line_origin + float(np.dot(point - line_origin, direction)) * direction


def _compose_transforms(first: Transform, second: Transform) -> Transform:
    return Transform(
        R=first.R @ second.R,
        t=first.R @ second.t + first.t,
    )


def _transform_line(transform: Transform, origin: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return transform.apply(origin), normalize(transform.R @ direction)


def _load_line_yaml(path: str | Path) -> tuple[np.ndarray, LineFit, dict[str, Any]]:
    data = load_yaml(path)
    line_block = data.get("line", data)
    if not isinstance(line_block, dict):
        raise RuntimeError(f"Line YAML must contain a mapping at {path}")
    origin = np.asarray(line_block["origin"], dtype=np.float64)
    direction = normalize(np.asarray(line_block["direction"], dtype=np.float64))
    points = np.asarray(line_block.get("points", []), dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        sample_extent = float(line_block.get("sample_extent_m", 0.5))
        points = np.asarray(
            [
                origin - sample_extent * direction,
                origin,
                origin + sample_extent * direction,
            ],
            dtype=np.float64,
        )
    line = LineFit(
        origin=origin,
        direction=direction,
        rms_distance=float(line_block.get("rms_distance", 0.0)),
        max_distance=float(line_block.get("max_distance", 0.0)),
    )
    report = {
        "source": str(data.get("source", "line_yaml")),
        "path": str(path),
        "sample_extent_m": float(line_block.get("sample_extent_m", 0.0)),
    }
    return points, line, report


def load_line_pair(pair_cfg: dict[str, Any]) -> tuple[LineCorrespondence, dict[str, Any]]:
    source_report: dict[str, Any]
    if "face_line_yaml" in pair_cfg and "light_line_yaml" in pair_cfg:
        face_points, face_line, face_report = _load_line_yaml(pair_cfg["face_line_yaml"])
        world_points, world_line, world_report = _load_line_yaml(pair_cfg["light_line_yaml"])
        source_report = {
            "face": face_report,
            "world": world_report,
        }
    else:
        face_seq = _load_sequence(pair_cfg["face_npz"])
        light_seq = _load_sequence(pair_cfg["light_npz"])
        face_points = _filter_valid_points(face_seq)
        world_points = _filter_valid_points(light_seq)
        if len(face_points) < 2 or len(world_points) < 2:
            raise RuntimeError(f"Line pair '{pair_cfg.get('label', 'unnamed')}' has too few valid 3D points.")
        face_line = fit_line_3d(face_points)
        world_line = fit_line_3d(world_points)
        source_report = {
            "face": {"source": "sequence_npz", "path": str(pair_cfg["face_npz"])},
            "world": {"source": "sequence_npz", "path": str(pair_cfg["light_npz"])},
        }
    default_label = pair_cfg.get("face_npz") or pair_cfg.get("face_line_yaml") or "unnamed"
    pair = LineCorrespondence(
        label=str(pair_cfg.get("label", Path(str(default_label)).stem)),
        face_points=face_points,
        world_points=world_points,
        face_line=face_line,
        world_line=world_line,
    )
    report = {
        "label": pair.label,
        "num_face_points": int(len(face_points)),
        "num_world_points": int(len(world_points)),
        "face_line_fit_rms_m": float(face_line.rms_distance),
        "face_line_fit_max_m": float(face_line.max_distance),
        "world_line_fit_rms_m": float(world_line.rms_distance),
        "world_line_fit_max_m": float(world_line.max_distance),
        "source": source_report,
    }
    return pair, report


def _rotation_from_direction_sets(source_dirs: np.ndarray, target_dirs: np.ndarray) -> np.ndarray:
    covariance = source_dirs.T @ target_dirs
    U, _, Vt = np.linalg.svd(covariance)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return R


def _solve_translation_for_lines(R: np.ndarray, line_pairs: list[LineCorrespondence]) -> np.ndarray:
    projector_rows: list[np.ndarray] = []
    rhs_rows: list[np.ndarray] = []
    identity = np.eye(3, dtype=np.float64)
    for pair in line_pairs:
        direction = pair.world_line.direction
        projector = identity - np.outer(direction, direction)
        projector_rows.append(projector)
        rhs_rows.append(projector @ (pair.world_line.origin - R @ pair.face_line.origin))
    A = np.vstack(projector_rows)
    b = np.concatenate(rhs_rows)
    t, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    return t


def _line_alignment_score(R: np.ndarray, t: np.ndarray, line_pairs: list[LineCorrespondence],
                          direction_weight: float, line_distance_weight: float) -> float:
    score = 0.0
    identity = np.eye(3, dtype=np.float64)
    for pair in line_pairs:
        direction_residual = 1.0 - abs(float(np.dot(R @ pair.face_line.direction, pair.world_line.direction)))
        projector = identity - np.outer(pair.world_line.direction, pair.world_line.direction)
        origin_distance = np.linalg.norm(projector @ (R @ pair.face_line.origin + t - pair.world_line.origin))
        score += direction_weight * direction_residual**2 + line_distance_weight * origin_distance**2
    return float(score)


def _initial_transform(line_pairs: list[LineCorrespondence], direction_weight: float,
                       line_distance_weight: float) -> Transform:
    source_dirs = np.asarray([pair.face_line.direction for pair in line_pairs], dtype=np.float64)
    target_dirs = np.asarray([pair.world_line.direction for pair in line_pairs], dtype=np.float64)
    best_transform: Transform | None = None
    best_score = float("inf")
    for signs in product([-1.0, 1.0], repeat=len(line_pairs)):
        signed_targets = target_dirs * np.asarray(signs, dtype=np.float64).reshape(-1, 1)
        R = _rotation_from_direction_sets(source_dirs, signed_targets)
        t = _solve_translation_for_lines(R, line_pairs)
        score = _line_alignment_score(R, t, line_pairs, direction_weight, line_distance_weight)
        if score < best_score:
            best_score = score
            best_transform = Transform(R=R, t=t)
    if best_transform is None:
        raise RuntimeError("Failed to build an initial transform from line pairs.")
    return best_transform


def _refine_transform(initial: Transform, line_pairs: list[LineCorrespondence],
                      direction_weight: float, line_distance_weight: float) -> Transform:
    identity = np.eye(3, dtype=np.float64)

    def residuals(params: np.ndarray) -> np.ndarray:
        R = rotvec_to_matrix(params[:3])
        t = params[3:]
        parts: list[np.ndarray] = []
        for pair in line_pairs:
            projector = identity - np.outer(pair.world_line.direction, pair.world_line.direction)
            line_offset = projector @ (R @ pair.face_line.origin + t - pair.world_line.origin)
            direction_error = np.cross(R @ pair.face_line.direction, pair.world_line.direction)
            parts.append(line_distance_weight * line_offset)
            parts.append(direction_weight * direction_error)
        return np.concatenate(parts)

    x0 = np.concatenate([matrix_to_rotvec(initial.R), initial.t.reshape(3)])
    result = least_squares(residuals, x0=x0, method="trf", loss="soft_l1")
    return Transform(R=rotvec_to_matrix(result.x[:3]), t=result.x[3:])


def _select_line(line_pairs: list[LineCorrespondence], label: str, role: str) -> LineCorrespondence:
    for pair in line_pairs:
        if pair.label == label:
            return pair
    raise RuntimeError(f"Frame definition references unknown {role} label '{label}'.")


def _build_light_world_transform(
    line_pairs: list[LineCorrespondence],
    frame_cfg: dict[str, Any],
) -> tuple[Transform, dict[str, Any]]:
    if len(line_pairs) < 2:
        raise RuntimeError("At least two line pairs are required to define the requested world frame.")

    primary_label = str(frame_cfg.get("primary_line_label", line_pairs[0].label))
    secondary_label = str(frame_cfg.get("secondary_line_label", line_pairs[1].label))
    primary = _select_line(line_pairs, primary_label, "primary_line")
    secondary = _select_line(line_pairs, secondary_label, "secondary_line")

    y_axis = _line_direction_from_order(primary.world_points, primary.world_line.direction)
    secondary_direction = _line_direction_from_order(secondary.world_points, secondary.world_line.direction)
    secondary_in_plane = secondary_direction - float(np.dot(secondary_direction, y_axis)) * y_axis
    if np.linalg.norm(secondary_in_plane) <= 1e-9:
        raise RuntimeError("Primary and secondary lines are too close to parallel to define the XY plane.")

    x_seed = normalize(secondary_in_plane)
    z_axis = normalize(np.cross(x_seed, y_axis))
    up_hint = normalize(np.asarray(frame_cfg.get("up_hint_light_local", [0.0, -1.0, 0.0]), dtype=np.float64))
    if float(np.dot(z_axis, up_hint)) < 0.0:
        z_axis = -z_axis
    x_axis = normalize(np.cross(y_axis, z_axis))

    origin_mode = str(frame_cfg.get("origin_mode", "primary_line_start_projection"))
    if origin_mode == "primary_line_centroid":
        origin_light = np.asarray(primary.world_line.origin, dtype=np.float64)
    elif origin_mode == "primary_line_start_projection":
        origin_light = _project_point_to_line(primary.world_points[0], primary.world_line.origin, y_axis)
    else:
        raise RuntimeError(f"Unsupported frame_definition.origin_mode: {origin_mode}")

    basis_light = np.column_stack([x_axis, y_axis, z_axis])
    R_light_to_world = basis_light.T
    t_light_to_world = -R_light_to_world @ origin_light
    transform = Transform(R=R_light_to_world, t=t_light_to_world)
    report = {
        "primary_line_label": primary_label,
        "secondary_line_label": secondary_label,
        "origin_mode": origin_mode,
        "up_hint_light_local": up_hint.tolist(),
        "origin_light_local": origin_light.tolist(),
        "x_axis_in_light_local": x_axis.tolist(),
        "y_axis_in_light_local": y_axis.tolist(),
        "z_axis_in_light_local": z_axis.tolist(),
        "primary_line_first_point_light_local": primary.world_points[0].tolist(),
        "primary_line_last_point_light_local": primary.world_points[-1].tolist(),
        "primary_line_positive_direction_from_recording_order": True,
        "secondary_line_first_point_light_local": secondary.world_points[0].tolist(),
        "secondary_line_last_point_light_local": secondary.world_points[-1].tolist(),
    }
    return transform, report


def _per_line_metrics(face_to_world: Transform, light_to_world: Transform, pair: LineCorrespondence) -> dict[str, Any]:
    world_origin, world_direction = _transform_line(light_to_world, pair.world_line.origin, pair.world_line.direction)
    transformed_origin = face_to_world.apply(pair.face_line.origin)
    transformed_points = face_to_world.apply(pair.face_points)
    origin_distance = point_line_distance(
        transformed_origin.reshape(1, 3),
        world_origin,
        world_direction,
    )[0]
    point_distances = point_line_distance(
        transformed_points,
        world_origin,
        world_direction,
    )
    angle_deg = float(
        np.degrees(
            np.arccos(
                np.clip(abs(float(np.dot(face_to_world.R @ pair.face_line.direction, world_direction))), -1.0, 1.0)
            )
        )
    )
    return {
        "label": pair.label,
        "direction_angle_error_deg": angle_deg,
        "transformed_face_origin_distance_to_world_line_m": float(origin_distance),
        "face_points_to_world_line_rmse_m": rms(point_distances),
        "face_points_to_world_line_max_m": float(np.max(point_distances)) if len(point_distances) else 0.0,
        "num_face_points": int(len(pair.face_points)),
        "num_world_points": int(len(pair.world_points)),
        "face_line_fit_rms_m": float(pair.face_line.rms_distance),
        "world_line_fit_rms_m": float(pair.world_line.rms_distance),
    }


def solve_unified_transform(config_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    line_pair_reports = []
    line_pairs: list[LineCorrespondence] = []
    for pair_cfg in cfg.get("line_pairs", []):
        pair, report = load_line_pair(pair_cfg)
        line_pairs.append(pair)
        line_pair_reports.append(report)

    observability_cfg = cfg.get("observability", {})
    observability = check_observability(
        line_pairs,
        min_line_pairs=int(observability_cfg.get("min_line_pairs", 2)),
        min_points_per_line=int(observability_cfg.get("min_points_per_line", 3)),
        min_nonparallel_angle_deg=float(observability_cfg.get("min_nonparallel_angle_deg", 5.0)),
    )

    world_frame = str(cfg.get("world_frame", "light_line_world_frame"))
    method = "line_to_line_multi_line"
    frame_definition_cfg = cfg.get("frame_definition", {})
    if not observability.get("observability_ok", False):
        result = {
            "world_frame": world_frame,
            "T_face_to_world": None,
            "T_light_to_world": None,
            "observability_ok": False,
            "reason": observability.get("reason", "insufficient_line_constraints"),
            "method": method,
            "line_pairs": line_pair_reports,
            "observability_details": observability,
            "frame_definition": frame_definition_cfg,
        }
        save_yaml(output_path, result)
        return result

    optimization_cfg = cfg.get("optimization", {})
    direction_weight = float(optimization_cfg.get("direction_weight", 1.0))
    line_distance_weight = float(optimization_cfg.get("line_distance_weight", 1.0))
    face_to_light_initial = _initial_transform(line_pairs, direction_weight=direction_weight, line_distance_weight=line_distance_weight)
    face_to_light_refined = _refine_transform(
        face_to_light_initial,
        line_pairs,
        direction_weight=direction_weight,
        line_distance_weight=line_distance_weight,
    )

    try:
        light_to_world, frame_report = _build_light_world_transform(line_pairs, frame_definition_cfg)
    except RuntimeError as exc:
        result = {
            "world_frame": world_frame,
            "T_face_to_world": None,
            "T_light_to_world": None,
            "observability_ok": False,
            "reason": str(exc),
            "method": method,
            "line_pairs": line_pair_reports,
            "observability_details": observability,
            "frame_definition": frame_definition_cfg,
        }
        save_yaml(output_path, result)
        return result

    face_to_world = _compose_transforms(light_to_world, face_to_light_refined)
    per_line = [_per_line_metrics(face_to_world, light_to_world, pair) for pair in line_pairs]
    rmse_m = rms(np.asarray([item["face_points_to_world_line_rmse_m"] for item in per_line], dtype=np.float64))
    max_error_m = float(max(item["face_points_to_world_line_max_m"] for item in per_line))
    mean_angle_deg = float(np.mean([item["direction_angle_error_deg"] for item in per_line]))

    result = {
        "world_frame": world_frame,
        "T_face_to_world": face_to_world.to_yaml_dict(),
        "T_light_to_world": light_to_world.to_yaml_dict(),
        "method": method,
        "observability_ok": True,
        "num_lines": int(len(line_pairs)),
        "residual_rmse_m": rmse_m,
        "residual_max_m": max_error_m,
        "direction_error_mean_deg": mean_angle_deg,
        "line_pairs": per_line,
        "observability_details": observability,
        "frame_definition": frame_report,
        "intermediate_face_to_light_local": face_to_light_refined.to_yaml_dict(),
    }
    save_yaml(output_path, result)
    return result
