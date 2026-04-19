from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import platform


@dataclass(slots=True)
class MonitorInfo:
    index: int
    left: int
    top: int
    width: int
    height: int
    is_primary: bool
    name: str


def list_monitors() -> list[MonitorInfo]:
    if platform.system().lower() != "windows":
        return [MonitorInfo(index=0, left=0, top=0, width=1920, height=1080, is_primary=True, name="default")]

    user32 = ctypes.windll.user32

    class RECT(ctypes.Structure):
        _fields_ = [("left", wintypes.LONG), ("top", wintypes.LONG), ("right", wintypes.LONG), ("bottom", wintypes.LONG)]

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", RECT),
            ("rcWork", RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    monitors: list[MonitorInfo] = []
    MONITORINFOF_PRIMARY = 1

    def callback(hmonitor, _hdc, _lprc, _data):
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        user32.GetMonitorInfoW(hmonitor, ctypes.byref(info))
        rect = info.rcMonitor
        monitors.append(
            MonitorInfo(
                index=len(monitors),
                left=int(rect.left),
                top=int(rect.top),
                width=int(rect.right - rect.left),
                height=int(rect.bottom - rect.top),
                is_primary=bool(info.dwFlags & MONITORINFOF_PRIMARY),
                name=str(info.szDevice),
            )
        )
        return 1

    enum_proc = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(RECT), wintypes.LPARAM)
    user32.EnumDisplayMonitors(0, 0, enum_proc(callback), 0)
    return monitors or [MonitorInfo(index=0, left=0, top=0, width=1920, height=1080, is_primary=True, name="fallback")]
