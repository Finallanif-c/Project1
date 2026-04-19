from __future__ import annotations

import argparse

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from anti_glare.logging_utils import configure_logging
    from anti_glare.pipelines.offline_demo import run_offline_demo
except ModuleNotFoundError as exc:  # pragma: no cover - user environment dependency hint
    missing = exc.name or "required package"
    raise SystemExit(
        f"Missing dependency '{missing}'. Please run: pip install -r requirements.txt"
    ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline anti-glare demo from recorded videos.")
    parser.add_argument("--config", default="configs/offline_demo.example.yaml")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    configure_logging(args.log_level)
    run_offline_demo(args.config)


if __name__ == "__main__":
    main()
