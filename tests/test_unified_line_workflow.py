from __future__ import annotations

import math
import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anti_glare.config_io import save_yaml
from anti_glare.detection.dark_line import Line2DCandidate
from anti_glare.unification.solver import solve_unified_transform
from anti_glare.unification.stereo_line import reconstruct_stereo_line
from anti_glare.utils.geometry import point_line_distance


@contextmanager
def _workspace_temp_dir() -> Path:
    root = ROOT / "data" / "_codex_unify_test"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"case_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _project_points(points: np.ndarray, K: np.ndarray, D: np.ndarray, R: np.ndarray, T: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(R)
    projected, _ = cv2.projectPoints(points.astype(np.float64), rvec, T.reshape(3, 1), K, D)
    return projected.reshape(-1, 2)


class UnifiedLineWorkflowTests(unittest.TestCase):
    def test_reconstruct_stereo_line_recovers_known_3d_line(self) -> None:
        with _workspace_temp_dir() as root:
            stereo_path = root / "stereo.yaml"
            K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            D = np.zeros(5, dtype=np.float64)
            R = np.eye(3, dtype=np.float64)
            T = np.array([-0.2, 0.0, 0.0], dtype=np.float64)
            save_yaml(
                stereo_path,
                {
                    "left": {"K": K.tolist(), "D": D.tolist()},
                    "right": {"K": K.tolist(), "D": D.tolist()},
                    "R": R.tolist(),
                    "T": T.tolist(),
                },
            )

            true_origin = np.array([0.05, 0.1, 2.2], dtype=np.float64)
            true_direction = np.array([0.4, 0.2, 0.1], dtype=np.float64)
            true_direction /= np.linalg.norm(true_direction)
            world_points = np.asarray(
                [
                    true_origin - 0.5 * true_direction,
                    true_origin + 0.5 * true_direction,
                ],
                dtype=np.float64,
            )
            left_pixels = _project_points(world_points, K, D, np.eye(3), np.zeros(3))
            right_pixels = _project_points(world_points, K, D, R, T)
            left_segment = Line2DCandidate(
                p0=left_pixels[0],
                p1=left_pixels[1],
                score=1.0,
                length_px=float(np.linalg.norm(left_pixels[1] - left_pixels[0])),
                mean_darkness=200.0,
                contrast=40.0,
            )
            right_segment = Line2DCandidate(
                p0=right_pixels[0],
                p1=right_pixels[1],
                score=1.0,
                length_px=float(np.linalg.norm(right_pixels[1] - right_pixels[0])),
                mean_darkness=200.0,
                contrast=40.0,
            )

            reconstructed = reconstruct_stereo_line(stereo_path, left_segment, right_segment, sample_extent_m=0.5)
            recovered_origin = np.asarray(reconstructed["origin"], dtype=np.float64)
            recovered_direction = np.asarray(reconstructed["direction"], dtype=np.float64)
            self.assertGreater(abs(float(np.dot(recovered_direction, true_direction))), 0.999)
            self.assertLess(point_line_distance(recovered_origin.reshape(1, 3), true_origin, true_direction)[0], 1e-5)

    def test_solver_accepts_line_yaml_inputs(self) -> None:
        with _workspace_temp_dir() as root:
            angle = math.radians(18.0)
            R_face_to_world = np.array(
                [
                    [math.cos(angle), -math.sin(angle), 0.0],
                    [math.sin(angle), math.cos(angle), 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            t_face_to_world = np.array([0.25, -0.1, 0.2], dtype=np.float64)
            R_world_to_face = R_face_to_world.T
            t_world_to_face = -R_world_to_face @ t_face_to_world

            world_lines = {
                "line1": {
                    "origin": np.array([0.0, 0.0, 0.0], dtype=np.float64),
                    "direction": np.array([0.0, 1.0, 0.0], dtype=np.float64),
                },
                "line2": {
                    "origin": np.array([0.0, 0.0, 0.0], dtype=np.float64),
                    "direction": np.array([1.0, 0.0, 0.0], dtype=np.float64),
                },
            }

            line_pairs: list[dict[str, str]] = []
            for label, world_line in world_lines.items():
                world_points = np.asarray(
                    [
                        world_line["origin"] - 0.5 * world_line["direction"],
                        world_line["origin"],
                        world_line["origin"] + 0.5 * world_line["direction"],
                    ],
                    dtype=np.float64,
                )
                face_points = (R_world_to_face @ world_points.T).T + t_world_to_face.reshape(1, 3)
                face_direction = R_world_to_face @ world_line["direction"]
                face_origin = face_points[1]

                face_path = root / f"{label}_face.yaml"
                light_path = root / f"{label}_light.yaml"
                save_yaml(
                    face_path,
                    {
                        "source": "test",
                        "line": {
                            "origin": face_origin.tolist(),
                            "direction": face_direction.tolist(),
                            "points": face_points.tolist(),
                            "sample_extent_m": 0.5,
                            "rms_distance": 0.0,
                            "max_distance": 0.0,
                        },
                    },
                )
                save_yaml(
                    light_path,
                    {
                        "source": "test",
                        "line": {
                            "origin": world_line["origin"].tolist(),
                            "direction": world_line["direction"].tolist(),
                            "points": world_points.tolist(),
                            "sample_extent_m": 0.5,
                            "rms_distance": 0.0,
                            "max_distance": 0.0,
                        },
                    },
                )
                line_pairs.append(
                    {
                        "label": label,
                        "face_line_yaml": str(face_path),
                        "light_line_yaml": str(light_path),
                    }
                )

            config_path = root / "unified.yaml"
            output_path = root / "unified_result.yaml"
            save_yaml(
                config_path,
                {
                    "world_frame": "light_line_world_frame",
                    "observability": {
                        "min_line_pairs": 2,
                        "min_points_per_line": 3,
                        "min_nonparallel_angle_deg": 5.0,
                    },
                    "optimization": {
                        "direction_weight": 1.0,
                        "line_distance_weight": 1.0,
                    },
                    "frame_definition": {
                        "primary_line_label": "line1",
                        "secondary_line_label": "line2",
                        "origin_mode": "primary_line_centroid",
                        "up_hint_light_local": [0.0, 0.0, 1.0],
                    },
                    "line_pairs": line_pairs,
                },
            )

            result = solve_unified_transform(config_path, output_path)
            self.assertTrue(result["observability_ok"])
            recovered_R = np.asarray(result["T_face_to_world"]["R"], dtype=np.float64)
            recovered_t = np.asarray(result["T_face_to_world"]["t"], dtype=np.float64)
            for item in result["line_pairs"]:
                label = item["label"]
                world_line = world_lines[label]
                world_points = np.asarray(
                    [
                        world_line["origin"] - 0.5 * world_line["direction"],
                        world_line["origin"],
                        world_line["origin"] + 0.5 * world_line["direction"],
                    ],
                    dtype=np.float64,
                )
                face_points = (R_world_to_face @ world_points.T).T + t_world_to_face.reshape(1, 3)
                transformed = (recovered_R @ face_points.T).T + recovered_t.reshape(1, 3)
                distances = point_line_distance(transformed, world_line["origin"], world_line["direction"])
                self.assertTrue(np.all(distances < 1e-6))
                recovered_direction = recovered_R @ (R_world_to_face @ world_line["direction"])
                self.assertGreater(abs(float(np.dot(recovered_direction, world_line["direction"]))), 0.999999)


if __name__ == "__main__":
    unittest.main()
