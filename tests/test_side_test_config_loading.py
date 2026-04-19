from __future__ import annotations

import sys
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anti_glare.pipelines.side_test import quick_test_side


def _save_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _new_workspace_temp_dir() -> Path:
    temp_root = ROOT / ".tmp_test" / "side_test_config_loading"
    temp_root.mkdir(parents=True, exist_ok=True)
    case_dir = temp_root / f"case_{uuid4().hex}"
    case_dir.mkdir(parents=True, exist_ok=False)
    return case_dir


class QuickTestSideConfigLoadingTests(unittest.TestCase):
    def test_light_prefers_detector_config_when_available(self) -> None:
        root = _new_workspace_temp_dir()
        try:
            workflow_path = root / "workflow.yaml"
            detector_path = root / "detector.yaml"
            runtime_path = root / "runtime.yaml"

            _save_yaml(
                workflow_path,
                {
                    "paths": {
                        "camera_config": str(root / "cameras.yaml"),
                        "light_stereo_yaml": str(root / "light_stereo.yaml"),
                        "detector_config": str(detector_path),
                        "runtime_config": str(runtime_path),
                    }
                },
            )
            _save_yaml(detector_path, {"detector": {"method": "blob", "threshold": 199}})
            _save_yaml(runtime_path, {"detectors": {"light": {"method": "clahe_multi", "threshold": 245}}})

            with patch("anti_glare.pipelines.side_test.run_side_local_test", return_value={"ok": True}) as mocked_run:
                quick_test_side(workflow_path, "light")

            detector_cfg = mocked_run.call_args.kwargs["detector_cfg"]
            self.assertEqual(detector_cfg.get("method"), "blob")
            self.assertEqual(detector_cfg.get("threshold"), 199)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_light_falls_back_to_runtime_light_block_when_detector_config_missing(self) -> None:
        root = _new_workspace_temp_dir()
        try:
            workflow_path = root / "workflow.yaml"
            runtime_path = root / "runtime.yaml"

            _save_yaml(
                workflow_path,
                {
                    "paths": {
                        "camera_config": str(root / "cameras.yaml"),
                        "light_stereo_yaml": str(root / "light_stereo.yaml"),
                        "detector_config": str(root / "missing_detector.yaml"),
                        "runtime_config": str(runtime_path),
                    }
                },
            )
            _save_yaml(runtime_path, {"detectors": {"light": {"method": "max_response", "threshold": 211}}})

            with patch("anti_glare.pipelines.side_test.run_side_local_test", return_value={"ok": True}) as mocked_run:
                quick_test_side(workflow_path, "light")

            detector_cfg = mocked_run.call_args.kwargs["detector_cfg"]
            self.assertEqual(detector_cfg.get("method"), "max_response")
            self.assertEqual(detector_cfg.get("threshold"), 211)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_light_supports_legacy_runtime_detector_block(self) -> None:
        root = _new_workspace_temp_dir()
        try:
            workflow_path = root / "workflow.yaml"
            runtime_path = root / "runtime.yaml"

            _save_yaml(
                workflow_path,
                {
                    "paths": {
                        "camera_config": str(root / "cameras.yaml"),
                        "light_stereo_yaml": str(root / "light_stereo.yaml"),
                        "detector_config": str(root / "missing_detector.yaml"),
                        "runtime_config": str(runtime_path),
                    }
                },
            )
            _save_yaml(runtime_path, {"detector": {"method": "threshold", "threshold": 188}})

            with patch("anti_glare.pipelines.side_test.run_side_local_test", return_value={"ok": True}) as mocked_run:
                quick_test_side(workflow_path, "light")

            detector_cfg = mocked_run.call_args.kwargs["detector_cfg"]
            self.assertEqual(detector_cfg.get("method"), "threshold")
            self.assertEqual(detector_cfg.get("threshold"), 188)
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
