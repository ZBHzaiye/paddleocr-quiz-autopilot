"""
区域校准模块：两点坐标校准截屏区域，读写 region.json。
"""

import json
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import pyautogui

from config import REGION_PATH


@dataclass
class ScreenRegion:
    """屏幕截屏区域（绝对屏幕坐标）"""

    x: int
    y: int
    width: int
    height: int

    def as_tuple(self) -> Tuple[int, int, int, int]:
        """转为 pyautogui.screenshot(region=...) 所需格式"""
        return (self.x, self.y, self.width, self.height)

    def to_dict(self) -> Dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, data: Dict[str, int]) -> "ScreenRegion":
        return cls(x=data["x"], y=data["y"], width=data["width"], height=data["height"])


def calibrate_region() -> ScreenRegion:
    """
    两点校准：用户将鼠标移到小程序区域左上角、右下角，各按 Enter 确认。
    使用 position() 读取坐标，避免误触点击。
    """
    print("=" * 50)
    print("【区域校准】请将鼠标移到小程序答题区域的左上角，然后按 Enter...")
    input()
    x1, y1 = pyautogui.position()
    print(f"  左上角已记录: ({x1}, {y1})")

    print("请将鼠标移到小程序答题区域的右下角，然后按 Enter...")
    input()
    x2, y2 = pyautogui.position()
    print(f"  右下角已记录: ({x2}, {y2})")

    x = min(x1, x2)
    y = min(y1, y2)
    width = abs(x2 - x1)
    height = abs(y2 - y1)

    if width < 50 or height < 50:
        print("警告：区域过小，请重新校准。")
        return calibrate_region()

    region = ScreenRegion(x=x, y=y, width=width, height=height)
    save_region(region)
    print(f"校准完成，区域: x={x}, y={y}, width={width}, height={height}")
    return region


def save_region(region: ScreenRegion) -> None:
    """将截屏区域写入 region.json"""
    with open(REGION_PATH, "w", encoding="utf-8") as f:
        json.dump(region.to_dict(), f, ensure_ascii=False, indent=2)


def load_region() -> Optional[ScreenRegion]:
    """从 region.json 加载截屏区域"""
    if not REGION_PATH.exists():
        return None
    with open(REGION_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return ScreenRegion.from_dict(data)


def load_or_calibrate_region(skip_recalibrate_prompt: bool = False) -> ScreenRegion:
    """加载已有区域，或执行首次两点校准"""
    existing = load_region()
    if existing is not None:
        print(f"已加载截屏区域: {existing.to_dict()}")
        if skip_recalibrate_prompt:
            return existing
        answer = input("是否重新校准？[y/N]: ").strip().lower()
        if answer in ("y", "yes", "是"):
            return calibrate_region()
        return existing
    print("未找到 region.json，开始首次区域校准...")
    return calibrate_region()
