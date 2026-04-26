from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anti_glare.capture.devices import open_capture


class _FakeCapture:
    def __init__(self) -> None:
        self.opened = True
        self.set_calls: list[tuple[int, float]] = []
        self.get_calls: list[int] = []
        self.read_calls = 0
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.opened

    def set(self, prop_id: int, value: float) -> bool:
        self.set_calls.append((int(prop_id), float(value)))
        self.props[int(prop_id)] = float(value)
        return True

    def get(self, prop_id: int) -> float:
        self.get_calls.append(int(prop_id))
        return float(self.props.get(int(prop_id), 0.0))

    def read(self) -> tuple[bool, np.ndarray]:
        self.read_calls += 1
        return True, np.zeros((8, 8, 3), dtype=np.uint8)

    def release(self) -> None:
        self.opened = False


class CaptureDeviceTests(unittest.TestCase):
    def test_open_capture_disables_auto_exposure_and_reapplies_manual_controls(self) -> None:
        fake_cap = _FakeCapture()
        capture_cfg = {
            "width": 1280,
            "height": 720,
            "fps": 30,
            "mjpeg": True,
            "buffer_size": 1,
            "exposure": -6,
            "gain": 4,
            "backlight": 2,
            "control_apply_attempts": 1,
            "control_warmup_frames": 1,
        }

        with patch("anti_glare.capture.devices.cv2.VideoCapture", return_value=fake_cap):
            cap = open_capture(1, "dshow", capture_cfg)

        self.assertIs(cap, fake_cap)
        self.assertEqual(fake_cap.read_calls, 1)

        prop_sequence = [prop for prop, _ in fake_cap.set_calls]
        first_auto = prop_sequence.index(cv2.CAP_PROP_AUTO_EXPOSURE)
        first_exposure = prop_sequence.index(cv2.CAP_PROP_EXPOSURE)
        self.assertLess(first_auto, first_exposure)
        self.assertEqual(prop_sequence.count(cv2.CAP_PROP_AUTO_EXPOSURE), 2)
        self.assertEqual(prop_sequence.count(cv2.CAP_PROP_EXPOSURE), 2)
        self.assertEqual(prop_sequence.count(cv2.CAP_PROP_GAIN), 2)
        self.assertEqual(prop_sequence.count(cv2.CAP_PROP_BACKLIGHT), 2)
        self.assertIn(cv2.CAP_PROP_EXPOSURE, fake_cap.get_calls)
        self.assertIn(cv2.CAP_PROP_GAIN, fake_cap.get_calls)

    def test_open_capture_supports_explicit_auto_exposure_without_manual_values(self) -> None:
        fake_cap = _FakeCapture()
        capture_cfg = {
            "auto_exposure": True,
            "control_apply_attempts": 1,
            "control_warmup_frames": 0,
        }

        with patch("anti_glare.capture.devices.cv2.VideoCapture", return_value=fake_cap):
            open_capture(2, "dshow", capture_cfg)

        auto_calls = [value for prop, value in fake_cap.set_calls if prop == cv2.CAP_PROP_AUTO_EXPOSURE]
        self.assertEqual(auto_calls, [0.75, 0.75])
        self.assertEqual(fake_cap.read_calls, 0)


if __name__ == "__main__":
    unittest.main()
