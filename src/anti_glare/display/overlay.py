from __future__ import annotations

import tkinter as tk
from typing import Any

from anti_glare.display.monitor import list_monitors


class SpotOverlayDisplay:
    def __init__(self, display_cfg: dict[str, Any]) -> None:
        self.display_cfg = display_cfg
        self.debug = bool(display_cfg.get("debug_visualization", False))
        self._close_requested = False
        self._closed = False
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
        self.root.bind("<Escape>", self._on_close_request)
        self.root.bind("<KeyPress-q>", self._on_close_request)
        self.root.bind("<KeyPress-Q>", self._on_close_request)
        try:
            self.root.focus_force()
        except tk.TclError:
            pass

    def _on_close_request(self, _event: tk.Event | None = None) -> None:
        self._close_requested = True

    def should_close(self) -> bool:
        return self._close_requested

    def _draw_spot(self, x: float, y: float, radius_px: float, edge_softness_px: float) -> None:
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

    def update(
        self,
        pixels: tuple[float, float] | list[tuple[float, float]] | None,
        status_text: str | None = None,
    ) -> None:
        if self._close_requested or self._closed:
            return
        self.canvas.delete("all")
        if self.debug:
            self.canvas.create_rectangle(0, 0, self.monitor.width - 1, self.monitor.height - 1, outline="black")
        if pixels is None:
            normalized_pixels: list[tuple[float, float]] = []
        elif isinstance(pixels, tuple):
            normalized_pixels = [pixels]
        else:
            normalized_pixels = list(pixels)
        if normalized_pixels:
            radius_px = float(self.display_cfg.get("spot_radius_px", 80))
            edge_softness_px = float(self.display_cfg.get("edge_softness_px", 20))
            for pixel in normalized_pixels:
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
