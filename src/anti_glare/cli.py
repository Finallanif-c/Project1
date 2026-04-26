from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from anti_glare.calibration.mono import calibrate_mono_camera
from anti_glare.calibration.stereo import calibrate_stereo_pair
from anti_glare.capture.binding import preview_bound_cameras, record_bound_cameras, run_binding_wizard
from anti_glare.capture.sources import VideoFileSource, open_sources_from_camera_config
from anti_glare.config_io import load_yaml
from anti_glare.detection.triangulation import reconstruct_sequence
from anti_glare.logging_utils import configure_logging
from anti_glare.mapping.screen import compute_screen_hit, load_screen_config, save_screen_config
from anti_glare.pipelines.offline_demo import run_offline_demo
from anti_glare.pipelines.runtime import run_tracking_pipeline
from anti_glare.pipelines.simple_workflow import (
    quick_bind,
    quick_calibrate_mono,
    quick_calibrate_side,
    quick_calibrate_stereo,
    quick_demo_recording,
    quick_preview,
    quick_record_board,
    quick_record_unified,
    quick_run_live,
    quick_run_live_test,
    quick_set_screen_config,
    quick_unify,
    resolve_workflow_runtime_paths,
)
from anti_glare.pipelines.side_test import quick_test_side, run_side_local_test
from anti_glare.unification.solver import solve_unified_transform


def _load_block(path: str | Path, preferred_key: str) -> dict:
    data = load_yaml(path)
    if preferred_key in data and isinstance(data[preferred_key], dict):
        return data[preferred_key]
    return data


def _parse_vec3(values: list[str]) -> np.ndarray:
    if len(values) != 3:
        raise ValueError("Expected exactly three values.")
    return np.asarray([float(v) for v in values], dtype=np.float64)


def _optional_path(value: str | None) -> Path | None:
    return Path(value) if value else None


def _resolve_runtime_paths(args: argparse.Namespace) -> dict[str, Path]:
    workflow_paths = resolve_workflow_runtime_paths(args.workflow_config) if getattr(args, "workflow_config", None) else {}
    resolved = {
        "camera_config": _optional_path(getattr(args, "camera_config", None)) or workflow_paths.get("camera_config") or Path("configs/cameras.yaml"),
        "face_stereo": _optional_path(getattr(args, "face_stereo", None)) or workflow_paths.get("face_stereo"),
        "light_stereo": _optional_path(getattr(args, "light_stereo", None)) or workflow_paths.get("light_stereo"),
        "unified": _optional_path(getattr(args, "unified", None)) or workflow_paths.get("unified"),
        "screen_config": _optional_path(getattr(args, "screen_config", None)) or workflow_paths.get("screen_config") or Path("configs/screen.example.yaml"),
        "runtime_config": _optional_path(getattr(args, "runtime_config", None)) or workflow_paths.get("runtime_config") or Path("configs/runtime.example.yaml"),
    }
    missing = [key for key, value in resolved.items() if value is None]
    if missing:
        joined = ", ".join(sorted(missing))
        raise ValueError(
            f"Missing runtime path(s): {joined}. "
            "Pass them explicitly or provide --workflow-config configs/simple_workflow.yaml."
        )
    missing_files: list[str] = []
    for key, value in resolved.items():
        if value is None:
            continue
        if not value.exists():
            display = value if value.is_absolute() else (Path.cwd() / value).resolve()
            missing_files.append(f"  - {key}: {display}")
    if missing_files:
        raise FileNotFoundError("Missing runtime file(s):\n" + "\n".join(missing_files))
    return {key: value for key, value in resolved.items() if value is not None}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dynamic anti-glare calibration and runtime toolkit.")
    parser.add_argument("--log-level", default="INFO")
    subparsers = parser.add_subparsers(dest="command", required=True)

    bind_parser = subparsers.add_parser("bind-cameras", help="Run manual camera-role binding wizard.")
    bind_parser.add_argument("--config", default="configs/cameras.yaml")
    bind_parser.add_argument("--max-devices", type=int, default=12)
    bind_parser.add_argument("--backend", default="dshow")

    preview_parser = subparsers.add_parser("preview-cameras", help="Preview the four bound camera feeds.")
    preview_parser.add_argument("--config", default="configs/cameras.yaml")
    preview_parser.add_argument("--roles", nargs="+")

    record_parser = subparsers.add_parser("record-multicam", help="Record the four bound cameras for offline debugging.")
    record_parser.add_argument("--config", default="configs/cameras.yaml")
    record_parser.add_argument("--output-dir", required=True)
    record_parser.add_argument("--duration", type=float, default=30.0)
    record_parser.add_argument("--roles", nargs="+")

    mono_parser = subparsers.add_parser("calibrate-mono", help="Run mono camera calibration from an image folder.")
    mono_parser.add_argument("--camera-name", required=True)
    mono_parser.add_argument("--images-dir", required=True)
    mono_parser.add_argument("--pattern-config", default="configs/chessboard.example.yaml")
    mono_parser.add_argument("--output", required=True)
    mono_parser.add_argument("--report")
    mono_parser.add_argument("--failures-dir")

    stereo_parser = subparsers.add_parser("calibrate-stereo", help="Run stereo calibration from paired image folders.")
    stereo_parser.add_argument("--pair-name", required=True)
    stereo_parser.add_argument("--left-dir", required=True)
    stereo_parser.add_argument("--right-dir", required=True)
    stereo_parser.add_argument("--left-intrinsic", required=True)
    stereo_parser.add_argument("--right-intrinsic", required=True)
    stereo_parser.add_argument("--pattern-config", default="configs/chessboard.example.yaml")
    stereo_parser.add_argument("--output", required=True)
    stereo_parser.add_argument("--maps", required=True)
    stereo_parser.add_argument("--report")
    stereo_parser.add_argument("--preview-image")
    stereo_parser.add_argument("--left-timestamps")
    stereo_parser.add_argument("--right-timestamps")
    stereo_parser.add_argument("--max-delta-s", type=float, default=0.04)

    reconstruct_parser = subparsers.add_parser("reconstruct-sequence", help="Detect bright spots and triangulate a stereo recording.")
    reconstruct_parser.add_argument("--left-video", required=True)
    reconstruct_parser.add_argument("--right-video", required=True)
    reconstruct_parser.add_argument("--stereo", required=True)
    reconstruct_parser.add_argument("--detector-config", default="configs/detector.example.yaml")
    reconstruct_parser.add_argument("--output", required=True)
    reconstruct_parser.add_argument("--preview", action="store_true")

    side_test_parser = subparsers.add_parser("test-side-stereo", help="Test one stereo side; use unified coordinates when a valid unified calibration is provided.")
    side_test_parser.add_argument("--side", choices=["face", "light"], required=True)
    side_test_parser.add_argument("--camera-config", default="configs/cameras.yaml")
    side_test_parser.add_argument("--stereo", required=True)
    side_test_parser.add_argument("--detector-config", required=True)
    side_test_parser.add_argument("--unified")
    side_test_parser.add_argument("--output")
    side_test_parser.add_argument("--exposure", type=float)
    side_test_parser.add_argument("--backlight", type=float)

    unified_parser = subparsers.add_parser("solve-unified", help="Solve the face->world rigid transform from multiple corresponding lines.")
    unified_parser.add_argument("--config", default="configs/unified.example.yaml")
    unified_parser.add_argument("--output", required=True)

    map_parser = subparsers.add_parser("map-screen", help="Map one eye/light 3D pair to screen pixels.")
    map_parser.add_argument("--screen-config", default="configs/screen.example.yaml")
    map_parser.add_argument("--eye", nargs=3, required=True)
    map_parser.add_argument("--light", nargs=3, required=True)

    screen_parser = subparsers.add_parser("set-screen", help="Create/update a screen config from four world-space corners.")
    screen_parser.add_argument("--output", required=True)
    screen_parser.add_argument("--width-px", type=int, required=True)
    screen_parser.add_argument("--height-px", type=int, required=True)
    screen_parser.add_argument("--c0", nargs=3, required=True)
    screen_parser.add_argument("--c1", nargs=3, required=True)
    screen_parser.add_argument("--c2", nargs=3, required=True)
    screen_parser.add_argument("--c3", nargs=3, required=True)
    screen_parser.add_argument("--monitor-index", type=int, default=0)
    screen_parser.add_argument("--spot-radius-px", type=float, default=80.0)
    screen_parser.add_argument("--edge-softness-px", type=float, default=20.0)
    screen_parser.add_argument("--invert-y", dest="invert_y", action="store_true")
    screen_parser.add_argument("--no-invert-y", dest="invert_y", action="store_false")
    screen_parser.add_argument("--debug-visualization", dest="debug_visualization", action="store_true")
    screen_parser.add_argument("--no-debug-visualization", dest="debug_visualization", action="store_false")
    screen_parser.set_defaults(invert_y=False, debug_visualization=True)

    live_parser = subparsers.add_parser("run-live", help="Run the live end-to-end runtime pipeline.")
    live_parser.add_argument("--workflow-config")
    live_parser.add_argument("--camera-config")
    live_parser.add_argument("--face-stereo")
    live_parser.add_argument("--light-stereo")
    live_parser.add_argument("--unified")
    live_parser.add_argument("--screen-config")
    live_parser.add_argument("--runtime-config")

    demo_parser = subparsers.add_parser("demo-recording", help="Run the offline demo from recorded videos.")
    demo_parser.add_argument("--config", default="configs/offline_demo.example.yaml")

    gui_parser = subparsers.add_parser("gui", help="Launch the GUI workbench for quick workflow tasks.")
    gui_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")

    quick_bind_parser = subparsers.add_parser("quick-bind", help="Simple workflow: bind the four cameras.")
    quick_bind_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")

    quick_preview_parser = subparsers.add_parser("quick-preview", help="Simple workflow: preview the bound four-camera setup.")
    quick_preview_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")

    quick_board_parser = subparsers.add_parser("quick-record-board", help="Simple workflow: manually capture synchronized chessboard images for one side.")
    quick_board_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_board_parser.add_argument("--side", choices=["face", "light"], required=True)
    quick_board_parser.add_argument("--session")
    quick_board_parser.add_argument("--duration", type=float)
    quick_board_parser.add_argument("--exposure", type=float)
    quick_board_parser.add_argument("--backlight", type=float)
    quick_board_parser.add_argument("--gain", type=float)

    quick_unified_parser = subparsers.add_parser("quick-record-unified", help="Simple workflow: capture one synchronized four-camera image of a fixed black line.")
    quick_unified_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_unified_parser.add_argument("--label", required=True)
    quick_unified_parser.add_argument("--session")
    quick_unified_parser.add_argument("--duration", type=float)
    quick_unified_parser.add_argument("--face-exposure", type=float)
    quick_unified_parser.add_argument("--light-exposure", type=float)
    quick_unified_parser.add_argument("--face-backlight", type=float)
    quick_unified_parser.add_argument("--light-backlight", type=float)
    quick_unified_parser.add_argument("--face-gain", type=float)
    quick_unified_parser.add_argument("--light-gain", type=float)

    quick_mono_parser = subparsers.add_parser("quick-mono", help="Simple workflow: run both mono calibrations from the latest side capture session.")
    quick_mono_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_mono_parser.add_argument("--side", choices=["face", "light"], required=True)
    quick_mono_parser.add_argument("--session")

    quick_stereo_parser = subparsers.add_parser("quick-stereo", help="Simple workflow: run stereo calibration from the latest side capture session.")
    quick_stereo_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_stereo_parser.add_argument("--side", choices=["face", "light"], required=True)
    quick_stereo_parser.add_argument("--session")

    quick_side_parser = subparsers.add_parser("quick-calibrate-side", help="Simple workflow: run mono + stereo calibration for one side from the latest capture session.")
    quick_side_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_side_parser.add_argument("--side", choices=["face", "light"], required=True)
    quick_side_parser.add_argument("--session")

    quick_unify_solver_parser = subparsers.add_parser("quick-unify", help="Simple workflow: manually mark black lines on captured images and solve face/world alignment.")
    quick_unify_solver_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_unify_solver_parser.add_argument("--labels", nargs="+")
    quick_unify_solver_parser.add_argument("--preview", action="store_true")

    quick_screen_parser = subparsers.add_parser("quick-set-screen", help="Simple workflow: save screen corners to the workflow-configured screen YAML.")
    quick_screen_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_screen_parser.add_argument("--width-px", type=int, required=True)
    quick_screen_parser.add_argument("--height-px", type=int, required=True)
    quick_screen_parser.add_argument("--c0", nargs=3, required=True)
    quick_screen_parser.add_argument("--c1", nargs=3, required=True)
    quick_screen_parser.add_argument("--c2", nargs=3, required=True)
    quick_screen_parser.add_argument("--c3", nargs=3, required=True)
    quick_screen_parser.add_argument("--monitor-index", type=int, default=0)
    quick_screen_parser.add_argument("--spot-radius-px", type=float, default=80.0)
    quick_screen_parser.add_argument("--edge-softness-px", type=float, default=20.0)
    quick_screen_parser.add_argument("--invert-y", dest="invert_y", action="store_true")
    quick_screen_parser.add_argument("--no-invert-y", dest="invert_y", action="store_false")
    quick_screen_parser.add_argument("--debug-visualization", dest="debug_visualization", action="store_true")
    quick_screen_parser.add_argument("--no-debug-visualization", dest="debug_visualization", action="store_false")
    quick_screen_parser.set_defaults(invert_y=False, debug_visualization=True)

    quick_live_parser = subparsers.add_parser("quick-run-live", help="Simple workflow: run the live pipeline using paths from the workflow config.")
    quick_live_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_live_parser.add_argument("--face-exposure", type=float)
    quick_live_parser.add_argument("--light-exposure", type=float)
    quick_live_parser.add_argument("--face-backlight", type=float)
    quick_live_parser.add_argument("--light-backlight", type=float)

    quick_live_test_parser = subparsers.add_parser("quick-run-live-test", help="Simple workflow: run live pipeline with centered zoomed screen test overlay.")
    quick_live_test_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_live_test_parser.add_argument("--screen-zoom", type=float, default=2.0)
    quick_live_test_parser.add_argument("--face-exposure", type=float)
    quick_live_test_parser.add_argument("--light-exposure", type=float)
    quick_live_test_parser.add_argument("--face-backlight", type=float)
    quick_live_test_parser.add_argument("--light-backlight", type=float)

    quick_demo_parser = subparsers.add_parser("quick-demo-recording", help="Simple workflow: replay one recorded four-camera directory with workflow-resolved calibration.")
    quick_demo_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_demo_parser.add_argument("--video-dir", required=True)

    quick_test_parser = subparsers.add_parser("quick-test-side", help="Simple workflow: test face/light stereo, using unified coordinates when available.")
    quick_test_parser.add_argument("--workflow-config", default="configs/simple_workflow.yaml")
    quick_test_parser.add_argument("--side", choices=["face", "light"], required=True)
    quick_test_parser.add_argument("--output")
    quick_test_parser.add_argument("--exposure", type=float)
    quick_test_parser.add_argument("--backlight", type=float)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)

    if args.command == "bind-cameras":
        run_binding_wizard(args.config, max_devices=args.max_devices, backend=args.backend)
        return
    if args.command == "preview-cameras":
        preview_bound_cameras(args.config, roles=args.roles)
        return
    if args.command == "record-multicam":
        record_bound_cameras(args.config, args.output_dir, args.duration, roles=args.roles)
        return
    if args.command == "calibrate-mono":
        pattern_cfg = _load_block(args.pattern_config, "pattern")
        calibrate_mono_camera(args.camera_name, args.images_dir, pattern_cfg, args.output, args.report, args.failures_dir)
        return
    if args.command == "calibrate-stereo":
        pattern_cfg = _load_block(args.pattern_config, "pattern")
        calibrate_stereo_pair(
            pair_name=args.pair_name,
            left_dir=args.left_dir,
            right_dir=args.right_dir,
            left_intrinsic_path=args.left_intrinsic,
            right_intrinsic_path=args.right_intrinsic,
            pattern_cfg=pattern_cfg,
            output_yaml=args.output,
            output_maps=args.maps,
            report_yaml=args.report,
            preview_image_path=args.preview_image,
            left_timestamps=args.left_timestamps,
            right_timestamps=args.right_timestamps,
            max_delta_s=args.max_delta_s,
        )
        return
    if args.command == "reconstruct-sequence":
        detector_cfg = _load_block(args.detector_config, "detector")
        left_source = VideoFileSource("left", args.left_video)
        right_source = VideoFileSource("right", args.right_video)
        try:
            reconstruct_sequence(left_source, right_source, detector_cfg, args.stereo, args.output, preview=args.preview)
        finally:
            left_source.release()
            right_source.release()
        return
    if args.command == "test-side-stereo":
        detector_cfg = _load_block(args.detector_config, "detector")
        run_side_local_test(
            side=args.side,
            camera_config_path=args.camera_config,
            stereo_yaml_path=args.stereo,
            detector_cfg=detector_cfg,
            output_npz=args.output,
            exposure=args.exposure,
            backlight=args.backlight,
            unified_yaml_path=args.unified,
        )
        return
    if args.command == "solve-unified":
        solve_unified_transform(args.config, args.output)
        return
    if args.command == "map-screen":
        screen_cfg = load_screen_config(args.screen_config)
        hit = compute_screen_hit(_parse_vec3(args.eye), _parse_vec3(args.light), screen_cfg)
        print({
            "valid": hit.valid,
            "reason": hit.reason,
            "world_point": None if hit.world_point is None else hit.world_point.tolist(),
            "pixel": hit.pixel,
            "alpha": hit.alpha,
            "beta": hit.beta,
        })
        return
    if args.command == "set-screen":
        save_screen_config(
            output_path=args.output,
            width_px=args.width_px,
            height_px=args.height_px,
            C0=_parse_vec3(args.c0),
            C1=_parse_vec3(args.c1),
            C2=_parse_vec3(args.c2),
            C3=_parse_vec3(args.c3),
            display_cfg={
                "monitor_index": args.monitor_index,
                "spot_radius_px": args.spot_radius_px,
                "edge_softness_px": args.edge_softness_px,
                "invert_y": args.invert_y,
                "debug_visualization": args.debug_visualization,
            },
        )
        return
    if args.command == "run-live":
        try:
            runtime_paths = _resolve_runtime_paths(args)
        except (ValueError, FileNotFoundError) as exc:
            raise SystemExit(str(exc)) from exc
        runtime_cfg = load_yaml(runtime_paths["runtime_config"])
        camera_cfg = load_yaml(runtime_paths["camera_config"])
        sources = open_sources_from_camera_config(camera_cfg)
        run_tracking_pipeline(
            sources=sources,
            face_stereo_yaml=runtime_paths["face_stereo"],
            light_stereo_yaml=runtime_paths["light_stereo"],
            unified_yaml=runtime_paths["unified"],
            screen_yaml=runtime_paths["screen_config"],
            runtime_cfg=runtime_cfg,
        )
        return
    if args.command == "demo-recording":
        run_offline_demo(args.config)
        return
    if args.command == "gui":
        from anti_glare.gui.app import launch_gui

        launch_gui(default_workflow_config=args.workflow_config, default_log_level=args.log_level)
        return
    if args.command == "quick-bind":
        quick_bind(args.workflow_config)
        return
    if args.command == "quick-preview":
        quick_preview(args.workflow_config)
        return
    if args.command == "quick-record-board":
        quick_record_board(
            workflow_config_path=args.workflow_config,
            side=args.side,
            session_name=args.session,
            duration_s=args.duration,
            exposure=args.exposure,
            backlight=args.backlight,
            gain=args.gain,
        )
        return
    if args.command == "quick-record-unified":
        quick_record_unified(
            workflow_config_path=args.workflow_config,
            label=args.label,
            session_name=args.session,
            duration_s=args.duration,
            face_exposure=args.face_exposure,
            light_exposure=args.light_exposure,
            face_backlight=args.face_backlight,
            light_backlight=args.light_backlight,
            face_gain=args.face_gain,
            light_gain=args.light_gain,
        )
        return
    if args.command == "quick-mono":
        quick_calibrate_mono(args.workflow_config, args.side, session_name=args.session)
        return
    if args.command == "quick-stereo":
        quick_calibrate_stereo(args.workflow_config, args.side, session_name=args.session)
        return
    if args.command == "quick-calibrate-side":
        quick_calibrate_side(args.workflow_config, args.side, session_name=args.session)
        return
    if args.command == "quick-unify":
        quick_unify(args.workflow_config, labels=args.labels, preview=args.preview)
        return
    if args.command == "quick-set-screen":
        quick_set_screen_config(
            workflow_config_path=args.workflow_config,
            width_px=args.width_px,
            height_px=args.height_px,
            C0=_parse_vec3(args.c0),
            C1=_parse_vec3(args.c1),
            C2=_parse_vec3(args.c2),
            C3=_parse_vec3(args.c3),
            monitor_index=args.monitor_index,
            spot_radius_px=args.spot_radius_px,
            edge_softness_px=args.edge_softness_px,
            invert_y=args.invert_y,
            debug_visualization=args.debug_visualization,
        )
        return
    if args.command == "quick-run-live":
        quick_run_live(
            args.workflow_config,
            face_exposure=args.face_exposure,
            light_exposure=args.light_exposure,
            face_backlight=args.face_backlight,
            light_backlight=args.light_backlight,
        )
        return
    if args.command == "quick-run-live-test":
        quick_run_live_test(
            args.workflow_config,
            screen_zoom=args.screen_zoom,
            face_exposure=args.face_exposure,
            light_exposure=args.light_exposure,
            face_backlight=args.face_backlight,
            light_backlight=args.light_backlight,
        )
        return
    if args.command == "quick-demo-recording":
        quick_demo_recording(args.workflow_config, args.video_dir)
        return
    if args.command == "quick-test-side":
        quick_test_side(
            args.workflow_config,
            args.side,
            output_npz=args.output,
            exposure=args.exposure,
            backlight=args.backlight,
        )
        return
    parser.error(f"Unhandled command: {args.command}")
