"""
选项白块检测模块：用 OpenCV 在深蓝背景上定位白底圆角选项矩形。

题干长度不限——第一个选项白块之上的 OCR 文本均视为题干。
"""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from config import (
    WHITE_BOX_GAP_MAX,
    WHITE_BOX_GAP_MIN,
    WHITE_BOX_MAX_COUNT,
    WHITE_BOX_MAX_HEIGHT_RATIO,
    WHITE_BOX_MIN_COUNT,
    WHITE_BOX_MIN_HEIGHT,
    WHITE_BOX_MIN_WIDTH_RATIO,
    WHITE_BOX_MIN_Y_RATIO,
    WHITE_BOX_TIMER_AREA_RATIO,
    WHITE_HSV_S_MAX,
    WHITE_HSV_V_MIN,
)


@dataclass
class OptionBox:
    """检测到的选项白块（区域截图坐标系）"""

    x: int
    y: int
    width: int
    height: int

    def to_bbox(self) -> List[List[float]]:
        """转为 EasyOCR 四点 bbox 格式，供点击与颜色检测"""
        x2 = self.x + self.width
        y2 = self.y + self.height
        return [
            [float(self.x), float(self.y)],
            [float(x2), float(self.y)],
            [float(x2), float(y2)],
            [float(self.x), float(y2)],
        ]


def _build_white_mask(bgr: np.ndarray) -> np.ndarray:
    """提取高亮低饱和区域（白底选项块）"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array([0, 0, WHITE_HSV_V_MIN], dtype=np.uint8),
        np.array([180, WHITE_HSV_S_MAX, 255], dtype=np.uint8),
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _is_timer_box(x: int, y: int, w: int, h: int, img_w: int, img_h: int) -> bool:
    """排除右上角计时器小白框"""
    area = w * h
    max_timer_area = img_w * img_h * WHITE_BOX_TIMER_AREA_RATIO
    return y < img_h * 0.2 and x > img_w * 0.5 and area < max_timer_area


def _filter_vertical_stack(
    candidates: List[Tuple[int, int, int, int]],
    img_w: int,
) -> List[Tuple[int, int, int, int]]:
    """保留宽度相近、垂直等距排列的白块（选项列）"""
    if not candidates:
        return []

    candidates.sort(key=lambda c: c[1])
    groups: List[List[Tuple[int, int, int, int]]] = []
    for c in candidates:
        placed = False
        for group in groups:
            ref = group[0]
            if abs(c[0] - ref[0]) < img_w * 0.1 and abs(c[2] - ref[2]) < img_w * 0.18:
                group.append(c)
                placed = True
                break
        if not placed:
            groups.append([c])

    best = max(groups, key=len)
    best.sort(key=lambda c: c[1])

    chain: List[Tuple[int, int, int, int]] = [best[0]]
    for c in best[1:]:
        prev = chain[-1]
        gap = c[1] - (prev[1] + prev[3])
        if WHITE_BOX_GAP_MIN <= gap <= WHITE_BOX_GAP_MAX:
            chain.append(c)

    if len(chain) >= WHITE_BOX_MIN_COUNT:
        return chain[:WHITE_BOX_MAX_COUNT]
    return best[:WHITE_BOX_MAX_COUNT]


def detect_option_boxes(bgr: np.ndarray) -> List[OptionBox]:
    """
    检测选项白底矩形列表，按 Y 从上到下排序。
    检测失败返回空列表（调用方回退 Y 坐标解析）。
    """
    img_h, img_w = bgr.shape[:2]
    mask = _build_white_mask(bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: List[Tuple[int, int, int, int]] = []
    min_width = int(img_w * WHITE_BOX_MIN_WIDTH_RATIO)
    max_height = int(img_h * WHITE_BOX_MAX_HEIGHT_RATIO)
    min_y = int(img_h * WHITE_BOX_MIN_Y_RATIO)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if _is_timer_box(x, y, w, h, img_w, img_h):
            continue
        if w < min_width or h < WHITE_BOX_MIN_HEIGHT or h > max_height:
            continue
        if y < min_y:
            continue
        candidates.append((x, y, w, h))

    stacked = _filter_vertical_stack(candidates, img_w)
    if len(stacked) < WHITE_BOX_MIN_COUNT:
        return []

    return [
        OptionBox(x=c[0], y=c[1], width=c[2], height=c[3])
        for c in stacked
    ]


def point_in_box(cx: float, cy: float, box: OptionBox, margin: int = 6) -> bool:
    """判断点是否落在选项白块内"""
    return (
        box.x - margin <= cx <= box.x + box.width + margin
        and box.y - margin <= cy <= box.y + box.height + margin
    )


def first_option_top(option_boxes: List[OptionBox]) -> float:
    """第一个选项白块的上边缘 Y"""
    return float(min(b.y for b in option_boxes))
