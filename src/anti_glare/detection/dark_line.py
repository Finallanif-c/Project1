from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from anti_glare.utils.ui import is_quit_key


@dataclass(slots=True)
class Line2DCandidate:
    p0: np.ndarray
    p1: np.ndarray
    score: float
    length_px: float
    mean_darkness: float
    contrast: float
    selection_mode: str = "candidate"

    @property
    def midpoint(self) -> np.ndarray:
        return 0.5 * (self.p0 + self.p1)

    @property
    def direction(self) -> np.ndarray:
        direction = self.p1 - self.p0
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-9:
            return np.asarray([1.0, 0.0], dtype=np.float64)
        return direction / norm

    @property
    def line_coeffs(self) -> np.ndarray:
        x0, y0 = self.p0
        x1, y1 = self.p1
        coeffs = np.asarray([y0 - y1, x1 - x0, x0 * y1 - x1 * y0], dtype=np.float64)
        norm = float(np.linalg.norm(coeffs[:2]))
        if norm <= 1e-9:
            return coeffs
        return coeffs / norm

    def to_dict(self) -> dict[str, Any]:
        return {
            "p0": self.p0.astype(float).tolist(),
            "p1": self.p1.astype(float).tolist(),
            "score": float(self.score),
            "length_px": float(self.length_px),
            "mean_darkness": float(self.mean_darkness),
            "contrast": float(self.contrast),
            "selection_mode": self.selection_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Line2DCandidate":
        return cls(
            p0=np.asarray(data["p0"], dtype=np.float64),
            p1=np.asarray(data["p1"], dtype=np.float64),
            score=float(data.get("score", 0.0)),
            length_px=float(data.get("length_px", np.linalg.norm(np.asarray(data["p1"]) - np.asarray(data["p0"])))),
            mean_darkness=float(data.get("mean_darkness", 0.0)),
            contrast=float(data.get("contrast", 0.0)),
            selection_mode=str(data.get("selection_mode", "candidate")),
        )


def draw_manual_line_markup(
    image: np.ndarray,
    marked_line: Line2DCandidate | None = None,
    clicked_points: list[np.ndarray] | None = None,
    title_lines: list[str] | None = None,
) -> np.ndarray:
    canvas = image.copy()
    points = clicked_points or []
    for idx, point in enumerate(points, start=1):
        center = tuple(np.round(point).astype(int))
        cv2.circle(canvas, center, 6, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            str(idx),
            (center[0] + 8, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    if marked_line is not None:
        cv2.line(
            canvas,
            tuple(np.round(marked_line.p0).astype(int)),
            tuple(np.round(marked_line.p1).astype(int)),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    y = 30
    for line in title_lines or []:
        cv2.putText(canvas, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        y += 30
    return canvas


def mark_line_manually(
    image: np.ndarray,
    window_name: str,
    title_lines: list[str] | None = None,
) -> Line2DCandidate:
    clicked_points: list[np.ndarray] = []

    def on_mouse(event: int, x: int, y: int, _flags: int, _userdata: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(clicked_points) >= 2:
                clicked_points.clear()
            clicked_points.append(np.asarray([x, y], dtype=np.float64))
        elif event == cv2.EVENT_RBUTTONDOWN:
            clicked_points.clear()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            marked_line = None
            if len(clicked_points) == 2:
                marked_line = Line2DCandidate(
                    p0=clicked_points[0],
                    p1=clicked_points[1],
                    score=0.0,
                    length_px=float(np.linalg.norm(clicked_points[1] - clicked_points[0])),
                    mean_darkness=0.0,
                    contrast=0.0,
                    selection_mode="manual",
                )
            help_lines = list(title_lines or [])
            help_lines.extend(
                [
                    "Manual line marking: left click two points on the same physical line",
                    "Press Enter to accept, r or right click to reset, q or Esc to cancel",
                ]
            )
            preview = draw_manual_line_markup(
                image=image,
                marked_line=marked_line,
                clicked_points=clicked_points,
                title_lines=help_lines,
            )
            cv2.imshow(window_name, preview)
            key = cv2.waitKey(20) & 0xFF
            if is_quit_key(key):
                raise RuntimeError(f"Manual line marking cancelled in {window_name}.")
            if key in {ord("r"), ord("R")}:
                clicked_points.clear()
                continue
            if key in {13, 10} and marked_line is not None:
                return marked_line
    finally:
        cv2.destroyWindow(window_name)


def load_or_mark_line_manually(
    image_path: str | Path,
    cached_selection: dict[str, Any] | None = None,
    window_name: str | None = None,
    title_lines: list[str] | None = None,
) -> Line2DCandidate:
    if cached_selection:
        return Line2DCandidate.from_dict(cached_selection)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    return mark_line_manually(
        image=image,
        window_name=window_name or f"mark_line_{Path(image_path).stem}",
        title_lines=title_lines,
    )
