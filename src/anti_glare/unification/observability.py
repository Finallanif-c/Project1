from __future__ import annotations

from typing import Any

import numpy as np

from anti_glare.types import LineCorrespondence
from anti_glare.utils.geometry import normalize


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a_n = normalize(a)
    b_n = normalize(b)
    cosine = float(np.clip(abs(np.dot(a_n, b_n)), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def check_observability(line_pairs: list[LineCorrespondence], min_line_pairs: int = 2,
                        min_points_per_line: int = 3,
                        min_nonparallel_angle_deg: float = 5.0) -> dict[str, Any]:
    if not line_pairs:
        return {"observability_ok": False, "reason": "no_line_pairs"}

    insufficient = [
        pair.label
        for pair in line_pairs
        if len(pair.face_points) < min_points_per_line or len(pair.world_points) < min_points_per_line
    ]
    if insufficient:
        return {
            "observability_ok": False,
            "reason": "line_pair_has_too_few_points",
            "line_labels": insufficient,
            "min_points_per_line": int(min_points_per_line),
        }

    if len(line_pairs) < min_line_pairs:
        return {
            "observability_ok": False,
            "reason": "need_at_least_two_line_pairs",
            "line_count": len(line_pairs),
        }

    direction_angles: list[dict[str, Any]] = []
    for i, first in enumerate(line_pairs):
        for second in line_pairs[i + 1:]:
            face_angle = _angle_deg(first.face_line.direction, second.face_line.direction)
            world_angle = _angle_deg(first.world_line.direction, second.world_line.direction)
            direction_angles.append(
                {
                    "pair": [first.label, second.label],
                    "face_angle_deg": face_angle,
                    "world_angle_deg": world_angle,
                }
            )
            if face_angle > min_nonparallel_angle_deg and world_angle > min_nonparallel_angle_deg:
                return {
                    "observability_ok": True,
                    "method": "line_to_line_multi_line",
                    "line_count": len(line_pairs),
                    "direction_angles": direction_angles,
                }

    return {
        "observability_ok": False,
        "reason": "line_pairs_are_parallel_or_nearly_parallel",
        "line_count": len(line_pairs),
        "min_nonparallel_angle_deg": float(min_nonparallel_angle_deg),
        "direction_angles": direction_angles,
    }
