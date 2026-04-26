from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from anti_glare.gui.tasks import ValidationError, build_cli_args, build_subprocess_command


class GuiTaskBuilderTests(unittest.TestCase):
    def test_quick_record_board_supports_optional_numeric_args(self) -> None:
        args = build_cli_args(
            task_key="quick_record_board",
            workflow_config="configs/simple_workflow.yaml",
            values={
                "side": "light",
                "session": "session_a",
                "duration": "8.5",
                "exposure": "-6",
                "backlight": "3",
                "gain": "4",
            },
        )
        self.assertEqual(
            args,
            [
                "quick-record-board",
                "--workflow-config",
                "configs/simple_workflow.yaml",
                "--side",
                "light",
                "--session",
                "session_a",
                "--duration",
                "8.5",
                "--exposure",
                "-6",
                "--backlight",
                "3",
                "--gain",
                "4",
            ],
        )

    def test_quick_record_unified_includes_face_and_light_backlight(self) -> None:
        args = build_cli_args(
            task_key="quick_record_unified",
            workflow_config="configs/simple_workflow.yaml",
            values={
                "label": "line_a",
                "face_exposure": "-6",
                "light_exposure": "-8",
                "face_backlight": "2",
                "light_backlight": "3",
                "face_gain": "1",
                "light_gain": "2",
            },
        )
        self.assertEqual(
            args,
            [
                "quick-record-unified",
                "--workflow-config",
                "configs/simple_workflow.yaml",
                "--label",
                "line_a",
                "--face-exposure",
                "-6",
                "--light-exposure",
                "-8",
                "--face-backlight",
                "2",
                "--light-backlight",
                "3",
                "--face-gain",
                "1",
                "--light-gain",
                "2",
            ],
        )

    def test_quick_unify_parses_labels_and_preview(self) -> None:
        args = build_cli_args(
            task_key="quick_unify",
            workflow_config="configs/simple_workflow.yaml",
            values={"labels": "line1, line2, line3", "preview": True},
        )
        self.assertEqual(
            args,
            [
                "quick-unify",
                "--workflow-config",
                "configs/simple_workflow.yaml",
                "--labels",
                "line1",
                "line2",
                "line3",
                "--preview",
            ],
        )

    def test_quick_set_screen_builds_boolean_switches(self) -> None:
        args = build_cli_args(
            task_key="quick_set_screen",
            workflow_config="configs/simple_workflow.yaml",
            values={
                "width_px": "1920",
                "height_px": "1080",
                "c0": "0,0,0",
                "c1": "1,0,0",
                "c2": "1,-1,0",
                "c3": "0,-1,0",
                "monitor_index": "1",
                "spot_radius_px": "95",
                "edge_softness_px": "25",
                "invert_y": True,
                "debug_visualization": False,
            },
        )
        self.assertIn("--invert-y", args)
        self.assertIn("--no-debug-visualization", args)
        self.assertNotIn("--no-invert-y", args)
        self.assertNotIn("--debug-visualization", args)

    def test_missing_required_value_raises_validation_error(self) -> None:
        with self.assertRaises(ValidationError):
            build_cli_args(
                task_key="quick_demo_recording",
                workflow_config="configs/simple_workflow.yaml",
                values={"video_dir": ""},
            )

    def test_build_subprocess_command_wraps_cli_module(self) -> None:
        cmd = build_subprocess_command(
            python_executable="python",
            task_key="quick_run_live",
            values={},
            workflow_config="configs/simple_workflow.yaml",
            log_level="debug",
        )
        self.assertEqual(cmd[:4], ["python", "-m", "anti_glare.cli", "--log-level"])
        self.assertEqual(cmd[4], "DEBUG")
        self.assertEqual(cmd[5:], ["quick-run-live", "--workflow-config", "configs/simple_workflow.yaml"])

    def test_quick_test_side_includes_exposure_and_backlight(self) -> None:
        args = build_cli_args(
            task_key="quick_test_side",
            workflow_config="configs/simple_workflow.yaml",
            values={
                "side": "light",
                "output": "data/out.npz",
                "exposure": "-7",
                "backlight": "4",
            },
        )
        self.assertEqual(
            args,
            [
                "quick-test-side",
                "--workflow-config",
                "configs/simple_workflow.yaml",
                "--side",
                "light",
                "--output",
                "data/out.npz",
                "--exposure",
                "-7",
                "--backlight",
                "4",
            ],
        )

    def test_quick_run_live_includes_camera_overrides(self) -> None:
        args = build_cli_args(
            task_key="quick_run_live",
            workflow_config="configs/simple_workflow.yaml",
            values={
                "face_exposure": "-6",
                "light_exposure": "-8",
                "face_backlight": "2",
                "light_backlight": "3",
            },
        )
        self.assertEqual(
            args,
            [
                "quick-run-live",
                "--workflow-config",
                "configs/simple_workflow.yaml",
                "--face-exposure",
                "-6",
                "--light-exposure",
                "-8",
                "--face-backlight",
                "2",
                "--light-backlight",
                "3",
            ],
        )

    def test_quick_run_live_test_includes_zoom_and_camera_overrides(self) -> None:
        args = build_cli_args(
            task_key="quick_run_live_test",
            workflow_config="configs/simple_workflow.yaml",
            values={
                "screen_zoom": "3",
                "face_exposure": "-6",
                "light_exposure": "-8",
                "face_backlight": "2",
                "light_backlight": "3",
            },
        )
        self.assertEqual(
            args,
            [
                "quick-run-live-test",
                "--workflow-config",
                "configs/simple_workflow.yaml",
                "--screen-zoom",
                "3",
                "--face-exposure",
                "-6",
                "--light-exposure",
                "-8",
                "--face-backlight",
                "2",
                "--light-backlight",
                "3",
            ],
        )


if __name__ == "__main__":
    unittest.main()
