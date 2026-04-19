from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anti_glare.mapping.screen import build_screen_config, compute_screen_hit


class ScreenMappingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.screen_cfg = build_screen_config(
            width_px=1920,
            height_px=1080,
            C0=np.array([0.0, 0.0, 0.0]),
            C1=np.array([1.0, 0.0, 0.0]),
            C2=np.array([1.0, 1.0, 0.0]),
            C3=np.array([0.0, 1.0, 0.0]),
            display_cfg={"invert_y": False},
        )

    def test_c0_maps_to_top_left_when_not_inverting_y(self) -> None:
        hit = compute_screen_hit(
            np.array([0.0, 0.0, -1.0]),
            np.array([0.0, 0.0, 1.0]),
            self.screen_cfg,
        )
        self.assertTrue(hit.valid)
        self.assertEqual(hit.pixel, (0.0, 0.0))

    def test_intersection_must_stay_between_eye_and_light(self) -> None:
        hit = compute_screen_hit(
            np.array([0.0, 0.0, -1.0]),
            np.array([0.0, 0.0, -0.5]),
            self.screen_cfg,
        )
        self.assertFalse(hit.valid)
        self.assertEqual(hit.reason, "intersection_beyond_light")

    def test_inconsistent_four_corners_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_screen_config(
                width_px=1920,
                height_px=1080,
                C0=np.array([0.0, 0.0, 0.0]),
                C1=np.array([1.0, 0.0, 0.0]),
                C2=np.array([1.3, 1.0, 0.0]),
                C3=np.array([0.0, 1.0, 0.0]),
                display_cfg={"invert_y": False},
            )


if __name__ == "__main__":
    unittest.main()
