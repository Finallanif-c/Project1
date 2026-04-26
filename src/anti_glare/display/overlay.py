from __future__ import annotations

import tkinter as tk
from typing import Any

from anti_glare.display.monitor import list_monitors


def _as_float_pair(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        return float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None


class SpotOverlayDisplay:
    def __init__(self, display_cfg: dict[str, Any]) -> None:
        self.display_cfg = display_cfg
        self.debug = bool(display_cfg.get("debug_visualization", False))
        self._close_requested = False
        self._closed = False
        self._key_events: list[str] = []
        monitors = list_monitors()
        index = min(int(display_cfg.get("monitor_index", 0)), len(monitors) - 1)
        self.monitor = monitors[index]
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        bg = "#ffffff" if not self.debug else "#f4f4f4"
        self.root.configure(bg=bg)
        geometry = f"{self.monitor.width}x{self.monitor.height}+{self.monitor.left}+{self.monitor.top}"
        self.root.geometry(geometry)
        self.canvas = tk.Canvas(self.root, bg=bg, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.bind("<KeyPress>", self._on_key_press)
        self.root.bind("<Escape>", self._on_close_request)
        self.root.bind("<KeyPress-q>", self._on_close_request)
        self.root.bind("<KeyPress-Q>", self._on_close_request)
        try:
            self.root.focus_force()
        except tk.TclError:
            pass

    def _on_close_request(self, _event: tk.Event | None = None) -> None:
        self._close_requested = True

    def _on_key_press(self, event: tk.Event) -> None:
        key = event.char or event.keysym
        if key:
            self._key_events.append(str(key))

    def should_close(self) -> bool:
        return self._close_requested

    def pop_key_events(self) -> list[str]:
        events = self._key_events
        self._key_events = []
        return events

    def _screen_size(self) -> tuple[float, float]:
        width = float(self.display_cfg.get("screen_width_px", self.monitor.width))
        height = float(self.display_cfg.get("screen_height_px", self.monitor.height))
        return max(1.0, width), max(1.0, height)

    def _zoom(self) -> float:
        return max(0.05, float(self.display_cfg.get("test_screen_zoom", 1.0)))

    def _map_pixel(self, x: float, y: float) -> tuple[float, float]:
        screen_w, screen_h = self._screen_size()
        zoom = self._zoom()
        if abs(zoom - 1.0) <= 1e-9 and not bool(self.display_cfg.get("test_screen_centered", False)):
            return x, y
        cx = 0.5 * float(self.monitor.width)
        cy = 0.5 * float(self.monitor.height)
        return cx + (x - 0.5 * screen_w) * zoom, cy + (y - 0.5 * screen_h) * zoom

    def _draw_test_guides(self) -> None:
        zoom = self._zoom()
        test_enabled = bool(self.display_cfg.get("test_screen_centered", False)) or abs(zoom - 1.0) > 1e-9
        if not test_enabled:
            return
        screen_w, screen_h = self._screen_size()
        cx = 0.5 * float(self.monitor.width)
        cy = 0.5 * float(self.monitor.height)
        original_rect = (
            cx - 0.5 * screen_w,
            cy - 0.5 * screen_h,
            cx + 0.5 * screen_w,
            cy + 0.5 * screen_h,
        )
        zoomed_corners = [
            self._map_pixel(0.0, 0.0),
            self._map_pixel(screen_w - 1.0, 0.0),
            self._map_pixel(screen_w - 1.0, screen_h - 1.0),
            self._map_pixel(0.0, screen_h - 1.0),
        ]
        self.canvas.create_rectangle(*original_rect, outline="#1d4ed8", width=2)
        self.canvas.create_polygon(*[coord for point in zoomed_corners for coord in point], outline="#16a34a", fill="", width=2)
        self.canvas.create_line(cx - 24, cy, cx + 24, cy, fill="#dc2626", width=2)
        self.canvas.create_line(cx, cy - 24, cx, cy + 24, fill="#dc2626", width=2)
        if self.debug:
            self.canvas.create_text(
                cx + 10,
                cy + 10,
                anchor="nw",
                text=f"screen center, zoom x{zoom:.2f}",
                fill="#dc2626",
                font=("Consolas", 14),
            )

    def _draw_spot(self, x: float, y: float, radius_px: float, edge_softness_px: float) -> None:
        x, y = self._map_pixel(x, y)
        radius_px *= self._zoom()
        edge_softness_px *= self._zoom()
        stipples = ["gray12", "gray25", "gray50", "gray75", ""]
        rings = max(1, len(stipples))
        for i, stipple in enumerate(reversed(stipples)):
            expand = edge_softness_px * (i / max(1, rings - 1))
            self.canvas.create_oval(
                x - radius_px - expand,
                y - radius_px - expand,
                x + radius_px + expand,
                y + radius_px + expand,
                fill="black",
                outline="black",
                stipple=stipple,
            )

    def _draw_shape(
        self,
        x: float,
        y: float,
        shape: list[tuple[float, float]],
        edge_softness_px: float,
    ) -> None:
        if len(shape) < 3:
            self._draw_spot(x, y, float(self.display_cfg.get("spot_radius_px", 80)), edge_softness_px)
            return
        cx, cy = self._map_pixel(x, y)
        zoom = self._zoom()
        offsets = [(dx * zoom, dy * zoom) for dx, dy in shape]
        max_radius = max((dx * dx + dy * dy) ** 0.5 for dx, dy in offsets)
        if max_radius <= 1e-6:
            self._draw_spot(x, y, float(self.display_cfg.get("spot_radius_px", 80)), edge_softness_px)
            return
        stipples = ["gray12", "gray25", "gray50", "gray75", ""]
        for i, stipple in enumerate(reversed(stipples)):
            expand = edge_softness_px * zoom * (i / max(1, len(stipples) - 1))
            scale = 1.0 + expand / max_radius
            points = []
            for dx, dy in offsets:
                points.extend([cx + dx * scale, cy + dy * scale])
            self.canvas.create_polygon(points, fill="black", outline="black", stipple=stipple)

    def update(
        self,
        pixels: tuple[float, float] | list[tuple[float, float]] | None,
        status_text: str | None = None,
        shapes: list[list[tuple[float, float]] | None] | None = None,
    ) -> None:
        if self._close_requested or self._closed:
            return
        self.canvas.delete("all")
        if self.debug:
            self.canvas.create_rectangle(0, 0, self.monitor.width - 1, self.monitor.height - 1, outline="black")
        self._draw_test_guides()
        if pixels is None:
            normalized_pixels: list[tuple[float, float]] = []
        elif isinstance(pixels, tuple):
            normalized_pixels = [pixels]
        else:
            normalized_pixels = list(pixels)
        if normalized_pixels:
            radius_px = float(self.display_cfg.get("spot_radius_px", 80))
            edge_softness_px = float(self.display_cfg.get("edge_softness_px", 20))
            for idx, pixel in enumerate(normalized_pixels):
                shape = shapes[idx] if shapes is not None and idx < len(shapes) else None
                if shape:
                    self._draw_shape(pixel[0], pixel[1], shape, edge_softness_px)
                else:
                    self._draw_spot(pixel[0], pixel[1], radius_px, edge_softness_px)
        if self.debug and status_text:
            self.canvas.create_text(20, 20, anchor="nw", text=status_text, fill="black", font=("Consolas", 16))
        self.root.update_idletasks()
        self.root.update()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.root.destroy()
        except tk.TclError:
            pass
