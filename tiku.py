"""
题库管理模块：负责 tiku.json 的加载、模糊查询、追加与安全写入。
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

from config import FUZZY_QUESTION_CROSS_THRESHOLD, FUZZY_QUESTION_THRESHOLD, TIKU_PATH
from ocr_engine import count_matched_answers, fuzzy_similarity, normalize_question_key

if TYPE_CHECKING:
    from ocr_engine import OptionInfo


class TikuStore:
    """tiku.json 读写封装，支持题干模糊匹配"""

    def __init__(self, path: Path = TIKU_PATH) -> None:
        self.path = path
        self._data: Dict[str, List[str]] = {}
        self.load()

    def load(self) -> None:
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self._data = {k: list(v) for k, v in raw.items()}
        else:
            self._data = {}
            self.save()

    def save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def get(self, question_key: str) -> Optional[List[str]]:
        result = self.find_answers(question_key)
        return result[1] if result else None

    def find_answers(
        self,
        question_key: str,
        options: Optional[List["OptionInfo"]] = None,
    ) -> Optional[Tuple[str, List[str]]]:
        """
        排序反选查找：在整个题库中找最像的题干，结合选项交叉验证。

        高置信度（>= FUZZY_QUESTION_THRESHOLD）：题干足够像即命中。
        中置信度（>= FUZZY_QUESTION_CROSS_THRESHOLD）：题干有点像 + 答案能匹配选项 → 命中。
        """
        norm_key = normalize_question_key(question_key)

        if norm_key in self._data:
            answers = list(self._data[norm_key])
            if options is not None and count_matched_answers(options, answers) == 0:
                return None
            return norm_key, answers

        best_key: Optional[str] = None
        best_score = 0.0
        for stored_key in self._data:
            score = fuzzy_similarity(norm_key, normalize_question_key(stored_key))
            if score > best_score:
                best_score = score
                best_key = stored_key

        if best_key is None:
            return None

        answers = list(self._data[best_key])

        if best_score >= FUZZY_QUESTION_THRESHOLD:
            if options is not None and count_matched_answers(options, answers) == 0:
                return None
            return best_key, answers

        if best_score >= FUZZY_QUESTION_CROSS_THRESHOLD and options is not None:
            if count_matched_answers(options, answers) >= 1:
                return best_key, answers

        return None

    def put(self, question_key: str, answers: List[str]) -> None:
        norm_key = normalize_question_key(question_key)
        self._data[norm_key] = list(answers)

    def put_answers(self, question_key: str, answers: List[str]) -> str:
        """
        写入答案：若题库已有相似题干则覆盖该条 key，避免 OCR 微差产生新 key。
        返回实际写入的 key。
        """
        found = self.find_answers(question_key, options=None)
        key = found[0] if found else normalize_question_key(question_key)
        self._data[key] = list(answers)
        return key

    def has(self, question_key: str) -> bool:
        return self.find_answers(question_key) is not None

    def count(self) -> int:
        return len(self._data)
