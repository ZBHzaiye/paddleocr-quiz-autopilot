"""
屏幕监视模块：轻量截屏对比，检测画面变化与稳定，再触发 OCR。

使用缩小后的灰度图做像素差分，避免频繁整页 EasyOCR。
"""

import time
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image

from calibrator import ScreenRegion
from config import (
    SCREEN_CHANGE_THRESHOLD,
    SCREEN_DIFF_WIDTH,
    SCREEN_POLL_INTERVAL_MS,
    SCREEN_STABLE_FRAMES,
    SCREEN_STABLE_THRESHOLD,
    SCREEN_WAIT_CHANGE_TIMEOUT_S,
    SCREEN_WAIT_STABLE_TIMEOUT_S,
)


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    rgb = np.array(pil_image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def capture_bgr(capture_fn: Callable[[], Image.Image]) -> np.ndarray:
    return pil_to_bgr(capture_fn())


def frame_fingerprint(bgr: np.ndarray, width: int = SCREEN_DIFF_WIDTH) -> np.ndarray:
    """将画面缩小为灰度浮点图，用于轻量对比"""
    h, w = bgr.shape[:2]
    height = max(1, int(h * width / w))
    small = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return gray.astype(np.float32)


def frame_diff(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    """两帧指纹的平均绝对差，越大表示变化越大"""
    return float(np.mean(np.abs(fp_a - fp_b)))


def wait_for_screen_stable(
    capture_fn: Callable[[], Image.Image],
    timeout_s: float = SCREEN_WAIT_STABLE_TIMEOUT_S,
) -> Optional[np.ndarray]:
    """
    等待画面连续若干帧保持稳定。
    返回稳定后的 BGR 截图；超时返回 None。
    """
    poll_s = SCREEN_POLL_INTERVAL_MS / 1000.0
    deadline = time.time() + timeout_s
    last_fp: Optional[np.ndarray] = None
    stable_count = 0

    while time.time() < deadline:
        bgr = capture_bgr(capture_fn)
        fp = frame_fingerprint(bgr)
        if last_fp is not None and frame_diff(last_fp, fp) < SCREEN_STABLE_THRESHOLD:
            stable_count += 1
            if stable_count >= SCREEN_STABLE_FRAMES:
                return bgr
        else:
            stable_count = 1
        last_fp = fp
        time.sleep(poll_s)

    return None


def wait_for_change_then_stable(
    capture_fn: Callable[[], Image.Image],
    reference_fp: np.ndarray,
    timeout_s: float = SCREEN_WAIT_CHANGE_TIMEOUT_S,
) -> Optional[np.ndarray]:
    """
    等待画面相对 reference_fp 发生明显变化，再等待稳定。
    用于答题后等待跳转到下一题。
    """
    poll_s = SCREEN_POLL_INTERVAL_MS / 1000.0
    deadline = time.time() + timeout_s
    changed = False

    while time.time() < deadline:
        bgr = capture_bgr(capture_fn)
        fp = frame_fingerprint(bgr)
        if not changed:
            if frame_diff(reference_fp, fp) >= SCREEN_CHANGE_THRESHOLD:
                changed = True
            time.sleep(poll_s)
            continue
        # 已检测到变化，等待稳定
        stable = wait_for_screen_stable(capture_fn, timeout_s=min(3.0, deadline - time.time()))
        if stable is not None:
            return stable
        time.sleep(poll_s)

    if not changed:
        print("  警告：等待画面变化超时，尝试直接识别当前屏")
        return capture_bgr(capture_fn)
    return None
