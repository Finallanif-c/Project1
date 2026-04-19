from __future__ import annotations

import cv2


def is_quit_key(key: int) -> bool:
    return key in {27, ord("q"), ord("Q")}


def wait_for_quit_key(delay_ms: int = 1) -> bool:
    return is_quit_key(cv2.waitKey(delay_ms) & 0xFF)
