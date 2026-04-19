from __future__ import annotations

from pathlib import Path

from anti_glare.capture.sources import load_timestamps_npz, open_sources_from_video_map
from anti_glare.config_io import load_yaml
from anti_glare.pipelines.runtime import run_tracking_pipeline


def run_offline_demo(config_path: str | Path) -> None:
    cfg = load_yaml(config_path)
    timestamp_map = None
    timestamps_npz = cfg.get("timestamps_npz")
    if timestamps_npz:
        timestamp_map = load_timestamps_npz(timestamps_npz)
    sources = open_sources_from_video_map(cfg["videos"], timestamp_map=timestamp_map)
    run_tracking_pipeline(
        sources=sources,
        face_stereo_yaml=cfg["calibration"]["face_stereo"],
        light_stereo_yaml=cfg["calibration"]["light_stereo"],
        unified_yaml=cfg["calibration"]["unified"],
        screen_yaml=cfg["screen_config"],
        runtime_cfg=cfg.get("runtime", {}),
    )
