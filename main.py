from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    from anti_glare.cli import main
except ModuleNotFoundError as exc:  # pragma: no cover - user environment dependency hint
    missing = exc.name or "required package"
    raise SystemExit(
        f"Missing dependency '{missing}'. Please run: pip install -r requirements.txt"
    ) from exc


if __name__ == "__main__":
    main()
