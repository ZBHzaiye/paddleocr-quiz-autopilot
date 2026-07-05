"""
题库去重：按题干相似度合并条目，多选保留选项更多的答案。

用法:
  python dedup_tiku.py              # 仅预览（dry-run）
  python dedup_tiku.py --apply      # 写回 tiku.json（会先备份 .bak）
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import FUZZY_QUESTION_THRESHOLD, TIKU_PATH
from ocr_engine import fuzzy_similarity, normalize_question_key

# 规范化后低于此长度的 key 视为噪声删除
DEDUP_MIN_KEY_LEN = 12

# OCR 常见错字，越少越好
_BAD_KEY_CHARS = set("眺酶")

# 合并时若双方含有不同行为类型标记，视为不同题，不合并
_BEHAVIOR_TYPE_TAGS = (
    "合格行为标准",
    "卓越行为标准",
    "负向行为标准",
    "负问行为标准",
)


def _behavior_type_tag(key: str) -> Optional[str]:
    for tag in _BEHAVIOR_TYPE_TAGS:
        if tag in key:
            return tag
    return None


def _polarity_tag(key: str) -> Optional[str]:
    """属于 / 不属于 类单选，方向相反不能合并"""
    if "不属于" in key or "不是" in key:
        return "not"
    if "属于" in key or "哪几项是" in key:
        return "is"
    return None


def _can_merge_keys(k1: str, k2: str, threshold: float) -> bool:
    if fuzzy_similarity(k1, k2) < threshold:
        return False
    t1, t2 = _behavior_type_tag(k1), _behavior_type_tag(k2)
    if t1 and t2 and t1 != t2:
        return False
    p1, p2 = _polarity_tag(k1), _polarity_tag(k2)
    if p1 and p2 and p1 != p2:
        return False
    return True


def _key_quality(key: str) -> Tuple[int, int, int, str]:
    """分数越高越适合保留为代表 key"""
    norm = normalize_question_key(key)
    bad = sum(1 for c in norm if c in _BAD_KEY_CHARS)
    junk_tail = 1 if re.search(r"[2\d]$", norm) else 0
    return (-bad, -junk_tail, -len(norm), key)


def _better_answers(a: List[str], b: List[str]) -> List[str]:
    """多选优先选项更多；条数相同则总字数更多"""
    if len(a) != len(b):
        return a if len(a) > len(b) else b
    score_a = sum(len(x) for x in a)
    score_b = sum(len(x) for x in b)
    return a if score_a >= score_b else b


def _union_find_clusters(keys: List[str], threshold: float) -> List[List[str]]:
    parent = {k: k for k in keys}

    def find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            if _can_merge_keys(k1, k2, threshold):
                union(k1, k2)

    groups: Dict[str, List[str]] = {}
    for k in keys:
        root = find(k)
        groups.setdefault(root, []).append(k)
    return list(groups.values())


def dedup_tiku(
    data: Dict[str, List[str]],
    threshold: float = FUZZY_QUESTION_THRESHOLD,
    min_key_len: int = DEDUP_MIN_KEY_LEN,
) -> Tuple[Dict[str, List[str]], List[Tuple[str, str, str]]]:
    """
    返回 (去重后数据, 变更记录)。
    变更记录每项: (旧key, 动作, 保留key)  动作为 merged | dropped
    """
    keys = list(data.keys())
    clusters = _union_find_clusters(keys, threshold)
    merged: Dict[str, List[str]] = {}
    changes: List[Tuple[str, str, str]] = []

    for cluster in clusters:
        keep_key = max(cluster, key=_key_quality)
        answers = data[keep_key]
        for k in cluster:
            if k != keep_key:
                answers = _better_answers(answers, data[k])
                changes.append((k, "merged", keep_key))
        norm_len = len(normalize_question_key(keep_key))
        if norm_len < min_key_len:
            for k in cluster:
                changes.append((k, "dropped", "(过短)"))
            continue
        merged[keep_key] = answers

    return merged, changes


def main() -> None:
    parser = argparse.ArgumentParser(description="题库相似度去重")
    parser.add_argument(
        "--apply",
        action="store_true",
        help="写回 tiku.json（自动备份为 tiku.json.bak）",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=FUZZY_QUESTION_THRESHOLD,
        help=f"相似度阈值（默认 {FUZZY_QUESTION_THRESHOLD}）",
    )
    args = parser.parse_args()

    if not TIKU_PATH.exists():
        print(f"未找到 {TIKU_PATH}")
        sys.exit(1)

    raw = json.loads(TIKU_PATH.read_text(encoding="utf-8"))
    merged, changes = dedup_tiku(raw, threshold=args.threshold)

    merged_n = len(merged)
    dropped = sum(1 for _, act, _ in changes if act == "dropped")
    merged_count = sum(1 for _, act, _ in changes if act == "merged")

    print(f"原 {len(raw)} 条 -> 去重后 {merged_n} 条")
    print(f"  合并 {merged_count} 条，删除(过短) {dropped} 条")

    print("\n变更预览（最多 40 条）:")
    for old, act, keep in changes[:40]:
        old_s = old if len(old) <= 55 else old[:52] + "..."
        if act == "merged":
            keep_s = keep if len(keep) <= 55 else keep[:52] + "..."
            print(f"  [{act}] {old_s}")
            print(f"         -> {keep_s}")
        else:
            print(f"  [{act}] {old_s}")
    if len(changes) > 40:
        print(f"  ... 还有 {len(changes) - 40} 条")

    if not args.apply:
        print("\n未写入。确认无误后执行: python dedup_tiku.py --apply")
        return

    backup = TIKU_PATH.with_suffix(".json.bak")
    shutil.copy2(TIKU_PATH, backup)
    TIKU_PATH.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n已备份: {backup}")
    print(f"已写回: {TIKU_PATH}（{merged_n} 条）")


if __name__ == "__main__":
    main()
