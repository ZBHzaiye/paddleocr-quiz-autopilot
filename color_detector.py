"""
颜色高亮检测模块：基于 OpenCV HSV 绿色掩膜统计与轮询等待高亮出现。
"""

import time
from typing import Callable, List, Optional

import cv2
import numpy as np

from config import (
    GREEN_HSV_LOWER,
    GREEN_HSV_UPPER,
    GREEN_MIN_PIXELS,
    GREEN_MULTI_STABLE_ROUNDS,
    GREEN_MULTI_TIMEOUT_MS,
    GREEN_POLL_INTERVAL_MS,
    GREEN_RELATIVE_THRESHOLD,
    GREEN_SINGLE_MIN_PIXELS,
    GREEN_SINGLE_RELATIVE_MIN,
    GREEN_SINGLE_RELATIVE_RATIO,
    GREEN_SINGLE_TIMEOUT_MS,
)
from ocr_engine import OptionInfo, bbox_to_rect


class ColorDetector:
    """HSV 绿色掩膜检测选项高亮"""

    @staticmethod
    def _option_green_counts(bgr_image: np.ndarray, options: List[OptionInfo]) -> List[int]:
        return [ColorDetector.green_pixel_count(bgr_image, opt.bbox) for opt in options]

    @staticmethod
    def _pick_greenest_index(
        counts: List[int],
        min_pixels: int = GREEN_SINGLE_MIN_PIXELS,
    ) -> int:
        """绝对阈值或相对胜出回退"""
        if not counts:
            return -1
        idx = int(max(range(len(counts)), key=lambda i: counts[i]))
        max_c = counts[idx]
        if max_c >= min_pixels:
            return idx
        if max_c < GREEN_SINGLE_RELATIVE_MIN:
            return -1
        sorted_counts = sorted(counts, reverse=True)
        second = sorted_counts[1] if len(sorted_counts) > 1 else 0
        if second <= 0 or max_c >= second * GREEN_SINGLE_RELATIVE_RATIO:
            return idx
        return -1

    @staticmethod
    def green_pixel_count(bgr_image: np.ndarray, bbox: List[List[float]]) -> int:
        x_min, y_min, x_max, y_max = bbox_to_rect(bbox)
        h, w = bgr_image.shape[:2]
        x_min = max(0, x_min)
        y_min = max(0, y_min)
        x_max = min(w, x_max)
        y_max = min(h, y_max)
        if x_max <= x_min or y_max <= y_min:
            return 0

        roi = bgr_image[y_min:y_max, x_min:x_max]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        lower = np.array(GREEN_HSV_LOWER, dtype=np.uint8)
        upper = np.array(GREEN_HSV_UPPER, dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        return int(np.count_nonzero(mask))

    @staticmethod
    def find_greenest_option(bgr_image: np.ndarray, options: List[OptionInfo]) -> int:
        counts = ColorDetector._option_green_counts(bgr_image, options)
        return ColorDetector._pick_greenest_index(counts)

    @staticmethod
    def find_all_green_options(bgr_image: np.ndarray, options: List[OptionInfo]) -> List[int]:
        counts = ColorDetector._option_green_counts(bgr_image, options)
        if not counts:
            return []
        max_count = max(counts)
        min_required = min(GREEN_MIN_PIXELS, GREEN_SINGLE_RELATIVE_MIN)
        if max_count < min_required:
            idx = ColorDetector._pick_greenest_index(counts, min_pixels=min_required)
            return [idx] if idx >= 0 else []

        threshold = max(min_required, max_count * GREEN_RELATIVE_THRESHOLD)
        indices = [i for i, c in enumerate(counts) if c >= threshold]
        if not indices:
            idx = ColorDetector._pick_greenest_index(counts, min_pixels=min_required)
            return [idx] if idx >= 0 else []
        return indices

    @staticmethod
    def wait_for_greenest_option(
        capture_bgr_fn: Callable[[], np.ndarray],
        options: List[OptionInfo],
        timeout_ms: int = GREEN_SINGLE_TIMEOUT_MS,
        poll_ms: int = GREEN_POLL_INTERVAL_MS,
        min_pixels: int = GREEN_SINGLE_MIN_PIXELS,
    ) -> int:
        """
        轮询截屏，直到某一选项绿色像素达标或超时。
        用于单选/判断题新题采集，替代固定 sleep。
        """
        deadline = time.time() + timeout_ms / 1000.0
        poll_s = poll_ms / 1000.0

        while time.time() < deadline:
            bgr = capture_bgr_fn()
            counts = ColorDetector._option_green_counts(bgr, options)
            idx = ColorDetector._pick_greenest_index(counts, min_pixels=min_pixels)
            if idx >= 0:
                return idx
            time.sleep(poll_s)
        return -1

    @staticmethod
    def wait_for_all_green_options(
        capture_bgr_fn: Callable[[], np.ndarray],
        options: List[OptionInfo],
        timeout_ms: int = GREEN_MULTI_TIMEOUT_MS,
        poll_ms: int = GREEN_POLL_INTERVAL_MS,
    ) -> List[int]:
        """轮询直到识别到变绿选项（多选），返回索引列表"""
        deadline = time.time() + timeout_ms / 1000.0
        poll_s = poll_ms / 1000.0
        last_indices: Optional[List[int]] = None
        stable_rounds = 0

        while time.time() < deadline:
            bgr = capture_bgr_fn()
            indices = ColorDetector.find_all_green_options(bgr, options)
            if indices:
                if indices == last_indices:
                    stable_rounds += 1
                    if stable_rounds >= GREEN_MULTI_STABLE_ROUNDS:
                        return indices
                else:
                    stable_rounds = 0
                    last_indices = indices
            time.sleep(poll_s)

        bgr = capture_bgr_fn()
        return ColorDetector.find_all_green_options(bgr, options)
