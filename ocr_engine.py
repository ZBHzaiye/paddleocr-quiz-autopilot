"""
视觉识字模块：OCR 引擎封装、题目/选项动态解析、答案匹配。
"""

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from calibrator import ScreenRegion
from config import (
    FINISH_SCREEN_KEYWORDS,
    FOOTER_KEYWORDS,
    FUZZY_OPTION_RANK_FLOOR,
    HEADER_UI_KEYWORDS,
    HEADER_UI_TIMER_RE,
    MAX_QUESTION_BODY_BLOCKS,
    MIN_ANSWER_TEXT_LEN,
    OCR_BACKEND,
    OCR_LANG,
    OCR_USE_GPU,
    OPTION_MERGE_GAP_RATIO,
    OPTION_OCR_UPSCALE,
    OPTION_PATTERN,
    OPTION_REFINE_TRIGGER_LEN,
    PK_FINISH_SCREEN_KEYWORDS,
    PK_QUESTION_AREA_BOTTOM,
    PK_QUESTION_AREA_TOP,
    QUESTION_BODY_GAP_RATIO,
    QUESTION_HEADER_RE,
    QUESTION_NUM_CROP_HEIGHT_RATIO,
    QUESTION_OPTION_MARGIN_PX,
    RUN_MODE,
    TYPE_MARKERS,
    WHITE_BOX_REJECT_TWO_FOR_SINGLE_MULTI,
)
from option_detector import OptionBox, detect_option_boxes, first_option_top, point_in_box


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class OptionInfo:
    """单个选项的文本与边界框（相对于区域截图的坐标）"""

    text: str
    bbox: List[List[float]]  # EasyOCR 四点格式 [[x1,y1], ...]


@dataclass
class QuestionInfo:
    """解析后的题目信息"""

    qtype: str  # "single" | "multi" | "judge" | "unknown"
    question_text: str
    question_key: str
    options: List[OptionInfo] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 文本与几何工具
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """合并空白、去除首尾空格，便于匹配"""
    return re.sub(r"\s+", "", text).strip()


def normalize_text_for_fuzzy(text: str) -> str:
    """模糊匹配前进一步去掉标点与空白"""
    text = normalize_text(text)
    return re.sub(r'[;；,，.。:：!！?？、\-—_""''\[\]【】（）()·]', "", text)


def fuzzy_similarity(a: str, b: str) -> float:
    """计算两段文本的相似度 0~1"""
    na = normalize_text_for_fuzzy(a)
    nb = normalize_text_for_fuzzy(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        shorter = min(len(na), len(nb))
        longer = max(len(na), len(nb))
        return shorter / longer * 0.95
    return SequenceMatcher(None, na, nb).ratio()


def strip_before_question_header(text: str) -> str:
    """去掉「第N题」之前的顶部 UI（用户名、计时器等）"""
    m = QUESTION_HEADER_RE.search(text)
    if m:
        return text[m.start() :]
    return text


def _strip_ui_noise(text: str) -> str:
    """去掉顶部 UI 噪声：'我司答人'、纯数字串、短名字等"""
    for kw in HEADER_UI_KEYWORDS:
        text = text.replace(kw, "")
    text = re.sub(r"(?<!\S)\d{1,3}(?!\S)", "", text)
    return text


def normalize_question_key(text: str) -> str:
    """生成题库 key：去掉 UI 噪声、题号、题型标记并规范化"""
    cleaned = strip_before_question_header(text)
    cleaned = _strip_ui_noise(cleaned)
    cleaned = re.sub(r"【单选题】|【多选题】|【判断题】", "", cleaned)
    cleaned = re.sub(r"\[单选题\]|\[多选题\]|\[判断题\]", "", cleaned)
    cleaned = re.sub(r"\(单选题\]|\(多选题\]|\(判断题\]", "", cleaned)
    cleaned = QUESTION_HEADER_RE.sub("", cleaned)
    return normalize_text_for_fuzzy(cleaned)


def is_valid_answer_text(text: str) -> bool:
    """答案文本是否足够长，避免填空碎片误入题库（非绿色路径）"""
    return len(normalize_text_for_fuzzy(text)) >= MIN_ANSWER_TEXT_LEN


def is_clickable_option_text(text: str) -> bool:
    """选项是否含有效文字，可用于点击匹配（含 1 字短选项）"""
    return bool(normalize_text_for_fuzzy(text))


def is_valid_answer_for_save(text: str, *, from_green: bool = False) -> bool:
    """是否允许写入题库；绿色采信时允许 1 字短答案"""
    norm = normalize_text_for_fuzzy(text)
    if not norm:
        return False
    if HEADER_UI_TIMER_RE.search(text.strip()):
        return False
    if from_green:
        return len(norm) >= 1
    return len(norm) >= MIN_ANSWER_TEXT_LEN


def extract_question_number(text: str) -> Optional[int]:
    """从文本中提取本场题号（仅用于防重复截屏，不作题库 key）"""
    m = re.search(r"第\s*(\d+)\s*题", text)
    return int(m.group(1)) if m else None


def peek_question_number(ocr: "OcrEngine", bgr: np.ndarray) -> Optional[int]:
    """
    轻量窥探当前题号：只 OCR 截图顶部条带，不做整屏识别。
    """
    if bgr is None or bgr.size == 0:
        return None
    h = bgr.shape[0]
    crop_h = max(40, int(h * QUESTION_NUM_CROP_HEIGHT_RATIO))
    crop = bgr[0:min(crop_h, h), :]
    small = cv2.resize(crop, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    results = ocr.read(small)
    text = " ".join(t for _, t, _ in results)
    return extract_question_number(text)


def bbox_center(bbox: List[List[float]]) -> Tuple[float, float]:
    """计算 EasyOCR 四点 bbox 的中心坐标"""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def bbox_top(bbox: List[List[float]]) -> float:
    return min(p[1] for p in bbox)


def bbox_bottom(bbox: List[List[float]]) -> float:
    return max(p[1] for p in bbox)


def bbox_to_rect(bbox: List[List[float]]) -> Tuple[int, int, int, int]:
    """四点 bbox 转为 (x_min, y_min, x_max, y_max)"""
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))


def is_footer_text(text: str) -> bool:
    """判断文本是否为底部功能按钮"""
    stripped = text.strip()
    if not stripped:
        return False
    norm = normalize_text(stripped)
    return any(kw in stripped or kw in norm for kw in FOOTER_KEYWORDS)


def is_header_ui_text(text: str) -> bool:
    """判断文本是否为顶部用户信息/计时器等 UI，不应作为题干/选项"""
    stripped = text.strip()
    if not stripped:
        return False
    if any(kw in stripped for kw in HEADER_UI_KEYWORDS):
        return True
    if HEADER_UI_TIMER_RE.search(stripped):
        return True
    if re.match(r"^\d{1,3}$", stripped):
        return True
    return False


def _is_pk_mode() -> bool:
    return RUN_MODE == "pk"


def _is_pk_ui_area(cy: float, img_h: float) -> bool:
    """PK 模式：Y 坐标在题干区域上方（< 20%）的文字属于 UI（头像、名字、分数）"""
    if img_h <= 0:
        return False
    return cy < img_h * PK_QUESTION_AREA_TOP


def _is_pk_question_area(cy: float, img_h: float) -> bool:
    """PK 模式：题干只取 20%~35% 高度范围内的 OCR 文字"""
    if img_h <= 0:
        return True
    y_ratio = cy / img_h
    return PK_QUESTION_AREA_TOP <= y_ratio <= PK_QUESTION_AREA_BOTTOM


def _pk_question_text_allowed(cy: float, img_h: float) -> bool:
    """PK 题干候选：不在顶部 UI 区，且落在题干 Y 区间内"""
    if _is_pk_ui_area(cy, img_h):
        return False
    return _is_pk_question_area(cy, img_h)


def is_finish_screen(
    results: List[Tuple[List[List[float]], str, float]],
) -> bool:
    """是否为练习/PK 结束页"""
    full_text = " ".join(text for _, text, _ in results)
    norm = normalize_text(full_text)
    if any(kw in full_text or kw in norm for kw in FINISH_SCREEN_KEYWORDS):
        return True
    if _is_pk_mode():
        return any(kw in full_text or kw in norm for kw in PK_FINISH_SCREEN_KEYWORDS)
    return False


def merge_bboxes(bboxes: List[List[List[float]]]) -> List[List[float]]:
    """将多个 OCR bbox 合并为一个外接矩形"""
    all_xs = [p[0] for b in bboxes for p in b]
    all_ys = [p[1] for b in bboxes for p in b]
    x_min, x_max = min(all_xs), max(all_xs)
    y_min, y_max = min(all_ys), max(all_ys)
    return [
        [x_min, y_min],
        [x_max, y_min],
        [x_max, y_max],
        [x_min, y_max],
    ]


def _find_question_header_index(
    sorted_results: List[Tuple[List[List[float]], str, float]],
) -> Optional[int]:
    """
    定位题目标题块：优先匹配「第N题」，避免仅因含「单选题」子串误匹配其他区域。
    """
    for i, (_, text, _) in enumerate(sorted_results):
        if QUESTION_HEADER_RE.search(text):
            return i
    for i, (_, text, _) in enumerate(sorted_results):
        if any(m in text for markers in TYPE_MARKERS.values() for m in markers):
            return i
    return None


def _collect_question_blocks(
    sorted_results: List[Tuple[List[List[float]], str, float]],
    header_idx: int,
) -> List[int]:
    """
    收集题干块：标题 + 至多 MAX_QUESTION_BODY_BLOCKS 行正文。
    不再按「无限向下合并直到大间距」的方式收集，避免白底选项被吞进题干。
    """
    indices: List[int] = [header_idx]
    header_bbox = sorted_results[header_idx][0]
    line_height = max(bbox_bottom(header_bbox) - bbox_top(header_bbox), 20.0)
    body_count = 0

    for i in range(header_idx + 1, len(sorted_results)):
        if body_count >= MAX_QUESTION_BODY_BLOCKS:
            break
        bbox, text, _ = sorted_results[i]
        if is_footer_text(text) or is_header_ui_text(text):
            break
        prev_bbox = sorted_results[indices[-1]][0]
        gap = bbox_top(bbox) - bbox_bottom(prev_bbox)
        if gap > line_height * QUESTION_BODY_GAP_RATIO:
            break
        indices.append(i)
        body_count += 1
        line_height = max(line_height, bbox_bottom(bbox) - bbox_top(bbox))

    return indices


def _merge_option_lines(
    raw_blocks: List[Tuple[List[List[float]], str]],
) -> List[OptionInfo]:
    """
    将相邻的 OCR 文本行合并为单个选项（同一白块内的多行文字）。
    选项之间的垂直间距通常明显大于同一选项内的行间距。
    """
    if not raw_blocks:
        return []

    merged: List[OptionInfo] = []
    current_bboxes: List[List[List[float]]] = [raw_blocks[0][0]]
    current_texts: List[str] = [raw_blocks[0][1]]
    line_height = max(
        bbox_bottom(raw_blocks[0][0]) - bbox_top(raw_blocks[0][0]), 20.0
    )

    for bbox, text in raw_blocks[1:]:
        gap = bbox_top(bbox) - bbox_bottom(current_bboxes[-1])
        if gap < line_height * OPTION_MERGE_GAP_RATIO:
            current_bboxes.append(bbox)
            current_texts.append(text)
            line_height = max(line_height, bbox_bottom(bbox) - bbox_top(bbox))
        else:
            merged.append(
                OptionInfo(
                    text=" ".join(current_texts),
                    bbox=merge_bboxes(current_bboxes),
                )
            )
            current_bboxes = [bbox]
            current_texts = [text]
            line_height = max(bbox_bottom(bbox) - bbox_top(bbox), 20.0)

    merged.append(
        OptionInfo(
            text=" ".join(current_texts),
            bbox=merge_bboxes(current_bboxes),
        )
    )
    return merged


def _white_box_result_valid(info: QuestionInfo, box_count: int) -> bool:
    """白块解析结果是否可信"""
    non_empty = sum(1 for o in info.options if normalize_text(o.text))
    if non_empty < 2:
        return False
    if (
        WHITE_BOX_REJECT_TWO_FOR_SINGLE_MULTI
        and info.qtype in ("single", "multi")
        and box_count == 2
    ):
        return False
    return True


def _debug_parse_failure(
    sorted_results: List[Tuple[List[List[float]], str, float]],
    question_block_indices: List[int],
    question_bottom_y: float,
    *,
    quiet: bool = False,
) -> None:
    """选项为空时打印调试信息，便于排查"""
    if quiet:
        return
    print("  [DEBUG] OCR 块数:", len(sorted_results))
    print("  [DEBUG] 题干块索引:", question_block_indices, "下边缘Y:", round(question_bottom_y, 1))
    for i, (bbox, text, _) in enumerate(sorted_results):
        cy = bbox_center(bbox)[1]
        flag = "题干" if i in question_block_indices else "候选"
        print(f"    [{i}] y={cy:.0f} ({flag}) {text[:40]}")


def _detect_qtype(full_text: str) -> str:
    for type_key, markers in TYPE_MARKERS.items():
        if any(m in full_text for m in markers):
            return type_key
    return "unknown"


def _parse_with_white_boxes(
    results: List[Tuple[List[List[float]], str, float]],
    option_boxes: List[OptionBox],
    img_h: int = 0,
) -> QuestionInfo:
    """
    白块分区解析：从「第N题」起至第一选项白块之上为题干，块内 OCR 归入选项。
    无题号标记（PK 模式）时，用 Y 坐标过滤顶部头像/名字区域。
    """
    sorted_results = sorted(results, key=lambda r: bbox_center(r[0])[1])
    full_text = " ".join(text for _, text, _ in sorted_results)
    qtype = _detect_qtype(full_text)
    boundary_y = first_option_top(option_boxes) - QUESTION_OPTION_MARGIN_PX
    header_idx = _find_question_header_index(sorted_results)

    question_parts: List[str] = []
    is_pk = _is_pk_mode()
    for i, (bbox, text, _) in enumerate(sorted_results):
        if header_idx is not None and i < header_idx:
            continue
        stripped = text.strip()
        if not stripped or is_header_ui_text(stripped) or is_footer_text(stripped):
            continue
        cy = bbox_center(bbox)[1]
        if is_pk:
            if not _pk_question_text_allowed(cy, float(img_h)):
                continue
            question_parts.append(stripped)
        elif cy < boundary_y:
            question_parts.append(stripped)

    if question_parts:
        question_text = " ".join(question_parts)
    elif is_pk:
        question_text = ""
    else:
        question_text = strip_before_question_header(full_text)
    question_key = normalize_question_key(question_text)

    options: List[OptionInfo] = []
    for box in option_boxes:
        texts: List[str] = []
        for bbox, text, _ in sorted_results:
            stripped = text.strip()
            if not stripped:
                continue
            cx, cy = bbox_center(bbox)
            if point_in_box(cx, cy, box):
                texts.append(stripped)
        opt_text = " ".join(texts)
        options.append(OptionInfo(text=opt_text, bbox=box.to_bbox()))

    return QuestionInfo(
        qtype=qtype,
        question_text=question_text,
        question_key=question_key,
        options=options,
    )


def _parse_with_y_coords(
    results: List[Tuple[List[List[float]], str, float]],
    *,
    quiet: bool = False,
    img_h: int = 0,
) -> QuestionInfo:
    """回退：Y 坐标分区解析（白块检测失败时使用）"""
    if not results:
        return QuestionInfo(qtype="unknown", question_text="", question_key="", options=[])

    sorted_results = sorted(results, key=lambda r: bbox_center(r[0])[1])
    is_pk = _is_pk_mode()

    filtered_texts: List[str] = []
    for bbox, text, _ in sorted_results:
        stripped = text.strip()
        if not stripped or is_header_ui_text(stripped):
            continue
        if is_pk:
            cy = bbox_center(bbox)[1]
            if not _pk_question_text_allowed(cy, float(img_h)):
                continue
        filtered_texts.append(stripped)
    full_text = " ".join(text for _, text, _ in sorted_results)
    clean_text = " ".join(filtered_texts)

    qtype = "unknown"
    for type_key, markers in TYPE_MARKERS.items():
        if any(m in full_text for m in markers):
            qtype = type_key
            break

    header_idx = _find_question_header_index(sorted_results)
    if header_idx is None:
        return QuestionInfo(
            qtype=qtype,
            question_text=clean_text,
            question_key=normalize_question_key(clean_text),
            options=[],
        )

    question_block_indices = _collect_question_blocks(sorted_results, header_idx)
    header_bbox = sorted_results[header_idx][0]
    line_height = max(bbox_bottom(header_bbox) - bbox_top(header_bbox), 20.0)

    question_bottom_y = max(
        bbox_bottom(sorted_results[i][0]) for i in question_block_indices
    )
    question_lines: List[str] = []
    for i in question_block_indices:
        bbox = sorted_results[i][0]
        stripped = sorted_results[i][1].strip()
        if is_pk and not _pk_question_text_allowed(bbox_center(bbox)[1], float(img_h)):
            continue
        question_lines.append(stripped)
    question_text = " ".join(question_lines)
    question_key = normalize_question_key(question_text)
    question_block_set = set(question_block_indices)

    footer_tops: List[float] = []
    for bbox, text, _ in sorted_results:
        if is_footer_text(text):
            footer_tops.append(bbox_top(bbox))
    footer_top_y = min(footer_tops) if footer_tops else float("inf")

    option_margin = line_height * 0.2
    raw_option_blocks: List[Tuple[List[List[float]], str]] = []

    for idx, (bbox, text, _) in enumerate(sorted_results):
        if idx in question_block_set:
            continue
        stripped = text.strip()
        if not stripped or is_footer_text(stripped) or is_header_ui_text(stripped):
            continue
        cy = bbox_center(bbox)[1]
        if cy <= question_bottom_y + option_margin:
            continue
        if bbox_top(bbox) >= footer_top_y - 5:
            continue
        raw_option_blocks.append((bbox, stripped))

    raw_option_blocks.sort(key=lambda item: bbox_center(item[0])[1])
    options = _merge_option_lines(raw_option_blocks)

    if not options:
        _debug_parse_failure(sorted_results, question_block_indices, question_bottom_y, quiet=quiet)

    return QuestionInfo(
        qtype=qtype,
        question_text=question_text,
        question_key=question_key,
        options=options,
    )


def parse_question_and_options(
    results: List[Tuple[List[List[float]], str, float]],
    bgr: Optional[np.ndarray] = None,
    *,
    quiet: bool = False,
) -> QuestionInfo:
    """
    解析题型、题干与选项。优先白块检测（需传入 bgr 截图），失败则回退 Y 坐标法。
    """
    if not results:
        return QuestionInfo(qtype="unknown", question_text="", question_key="", options=[])

    if bgr is not None:
        option_boxes = detect_option_boxes(bgr)
        if len(option_boxes) >= 2:
            info = _parse_with_white_boxes(results, option_boxes, img_h=bgr.shape[0])
            if info.options and _white_box_result_valid(info, len(option_boxes)):
                if not quiet:
                    print(f"  [白块] 检测到 {len(option_boxes)} 个选项区域")
                return info
            if info.options and not quiet:
                print(f"  [白块] 检出 {len(option_boxes)} 块但不可信，回退 Y 坐标解析")

    img_h = bgr.shape[0] if bgr is not None else 0
    return _parse_with_y_coords(results, quiet=quiet, img_h=img_h)


def _rank_match_scores(
    options: List[OptionInfo],
    answers: List[str],
) -> List[Tuple[float, int, int]]:
    """为每对 (answer, option) 计算相似度，返回 (score, a_idx, o_idx) 降序列表"""
    candidates: List[Tuple[float, int, int]] = []
    for a_idx, answer in enumerate(answers):
        for o_idx, opt in enumerate(options):
            if not is_clickable_option_text(opt.text):
                continue
            score = fuzzy_similarity(answer, opt.text)
            candidates.append((score, a_idx, o_idx))
    candidates.sort(reverse=True, key=lambda x: x[0])
    return candidates


def _greedy_assign(
    candidates: List[Tuple[float, int, int]],
    floor: float = FUZZY_OPTION_RANK_FLOOR,
) -> dict:
    """贪心分配：按分数从高到低，互斥地将答案绑定到选项"""
    used_opts: set = set()
    used_ans: set = set()
    matched: dict = {}
    for score, a_idx, o_idx in candidates:
        if a_idx in used_ans or o_idx in used_opts:
            continue
        if score < floor:
            break
        matched[a_idx] = o_idx
        used_ans.add(a_idx)
        used_opts.add(o_idx)
    return matched


def match_option_by_answer(
    options: List[OptionInfo],
    answer: str,
    exclude_indices: Optional[set] = None,
) -> Optional[OptionInfo]:
    """排序反选：在所有选项中找与答案最相似的一个（取代阈值过滤）"""
    exclude = exclude_indices or set()
    norm_answer = normalize_text_for_fuzzy(answer)

    for i, opt in enumerate(options):
        if i in exclude or not is_clickable_option_text(opt.text):
            continue
        norm_opt = normalize_text_for_fuzzy(opt.text)
        if norm_answer == norm_opt:
            return opt
        if norm_answer and norm_opt:
            ratio = min(len(norm_opt), len(norm_answer)) / max(len(norm_opt), len(norm_answer))
            if ratio > 0.7 and (norm_answer in norm_opt or norm_opt in norm_answer):
                return opt

    best_opt: Optional[OptionInfo] = None
    best_score = 0.0
    for i, opt in enumerate(options):
        if i in exclude or not is_clickable_option_text(opt.text):
            continue
        score = fuzzy_similarity(answer, opt.text)
        if score > best_score:
            best_score = score
            best_opt = opt

    if best_opt and best_score >= FUZZY_OPTION_RANK_FLOOR:
        return best_opt

    for i, opt in enumerate(options):
        if i in exclude or not is_clickable_option_text(opt.text):
            continue
        m = OPTION_PATTERN.match(opt.text.strip())
        if m and normalize_text_for_fuzzy(m.group(2)) == norm_answer:
            return opt
    return None


def match_answers_to_unique_indices(
    options: List[OptionInfo],
    answers: List[str],
) -> Optional[List[int]]:
    """排序反选：全局最优贪心分配，答案→选项互不重复"""
    candidates = _rank_match_scores(options, answers)
    matched = _greedy_assign(candidates)
    if len(matched) < len(answers):
        return None
    return [matched[i] for i in range(len(answers))]


def count_matched_answers(options: List[OptionInfo], answers: List[str]) -> int:
    """答案中有多少条能匹配到当前选项（支持部分命中）"""
    candidates = _rank_match_scores(options, answers)
    matched = _greedy_assign(candidates)
    return len(matched)


def options_need_refine(options: List[OptionInfo]) -> bool:
    """是否存在过短/空选项文本，需要白块 re-OCR"""
    for opt in options:
        if len(normalize_text_for_fuzzy(opt.text)) < OPTION_REFINE_TRIGGER_LEN:
            return True
    return False


def refine_options_if_needed(
    ocr: "OcrEngine",
    bgr: np.ndarray,
    info: QuestionInfo,
    tiku: object,
) -> QuestionInfo:
    """
    practice 按需 re-OCR：题库已命中或选项文本足够长则跳过。
    tiku 为 TikuStore 实例（避免循环 import 用 object）。
    """
    if not info.options or bgr is None:
        return info
    if tiku.find_answers(info.question_key, info.options):
        return info
    if not options_need_refine(info.options):
        return info
    print("  [选项] 题库未命中且选项较短，对白块 re-OCR...")
    return refine_option_texts(ocr, bgr, info)


def refine_option_texts(
    ocr: "OcrEngine",
    bgr: np.ndarray,
    info: QuestionInfo,
) -> QuestionInfo:
    """
    对每个选项白块裁剪放大后单独 OCR，提升短词选项识别率。
    仅当块内 OCR 结果非空时覆盖原文本。
    """
    if not info.options or bgr is None:
        return info
    h, w = bgr.shape[:2]
    refined: List[OptionInfo] = []
    for opt in info.options:
        x_min, y_min, x_max, y_max = bbox_to_rect(opt.bbox)
        pad = 4
        x_min = max(0, x_min - pad)
        y_min = max(0, y_min - pad)
        x_max = min(w, x_max + pad)
        y_max = min(h, y_max + pad)
        if x_max <= x_min or y_max <= y_min:
            refined.append(opt)
            continue
        crop = bgr[y_min:y_max, x_min:x_max]
        if OPTION_OCR_UPSCALE > 1:
            crop = cv2.resize(
                crop,
                None,
                fx=OPTION_OCR_UPSCALE,
                fy=OPTION_OCR_UPSCALE,
                interpolation=cv2.INTER_CUBIC,
            )
        texts = ocr.read_text_lines(crop)
        new_text = " ".join(texts).strip() if texts else opt.text.strip()
        refined.append(OptionInfo(text=new_text or opt.text, bbox=opt.bbox))
    return QuestionInfo(
        qtype=info.qtype,
        question_text=info.question_text,
        question_key=info.question_key,
        options=refined,
    )


def read_option_text_from_bgr(
    ocr: "OcrEngine",
    bgr: np.ndarray,
    opt: OptionInfo,
) -> str:
    """对单个选项区域 re-OCR，用于绿色采信后文本仍为空时"""
    h, w = bgr.shape[:2]
    x_min, y_min, x_max, y_max = bbox_to_rect(opt.bbox)
    pad = 4
    x_min = max(0, x_min - pad)
    y_min = max(0, y_min - pad)
    x_max = min(w, x_max + pad)
    y_max = min(h, y_max + pad)
    if x_max <= x_min or y_max <= y_min:
        return opt.text.strip()
    crop = bgr[y_min:y_max, x_min:x_max]
    if OPTION_OCR_UPSCALE > 1:
        crop = cv2.resize(
            crop,
            None,
            fx=OPTION_OCR_UPSCALE,
            fy=OPTION_OCR_UPSCALE,
            interpolation=cv2.INTER_CUBIC,
        )
    texts = ocr.read_text_lines(crop)
    return " ".join(texts).strip() or opt.text.strip()


# ---------------------------------------------------------------------------
# OCR 引擎（PaddleOCR / EasyOCR）
# ---------------------------------------------------------------------------


def _image_to_bgr(image: Union[Image.Image, np.ndarray]) -> np.ndarray:
    if isinstance(image, Image.Image):
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return image


class OcrEngine:
    """OCR 封装，统一返回 EasyOCR 格式 [(bbox, text, conf), ...]"""

    _paddle = None
    _easy_reader = None
    _backend: str = ""
    _using_gpu: Optional[bool] = None

    @staticmethod
    def _resolve_gpu() -> bool:
        if not OCR_USE_GPU:
            return False
        backend = OCR_BACKEND if OCR_BACKEND in ("paddle", "easyocr") else "paddle"
        if backend == "paddle":
            try:
                import paddle
                return bool(paddle.device.is_compiled_with_cuda()) and paddle.device.cuda.device_count() > 0
            except Exception:
                return False
        try:
            import torch
            return bool(torch.cuda.is_available())
        except ImportError:
            return False

    def _init_backend(self) -> None:
        if self._backend:
            return
        preferred = OCR_BACKEND if OCR_BACKEND in ("paddle", "easyocr") else "paddle"
        use_gpu = self._resolve_gpu()
        OcrEngine._using_gpu = use_gpu
        device = "GPU" if use_gpu else "CPU"

        if preferred == "paddle":
            try:
                # paddle 与 torch 同进程会冲突，须先于 EasyOCR 初始化
                import paddle  # noqa: F401
                from paddleocr import PaddleOCR
                print(f"正在初始化 PaddleOCR（{device}，首次运行可能较慢）...")
                OcrEngine._paddle = PaddleOCR(
                    use_angle_cls=True,
                    lang="ch",
                    use_gpu=use_gpu,
                    show_log=False,
                )
                OcrEngine._backend = "paddle"
                return
            except Exception as e:
                print(f"  PaddleOCR 初始化失败: {e}")
                print("  提示：paddle 与 torch 不能同进程共存；若需 EasyOCR 请设 OCR_BACKEND=easyocr 并重启程序")

        if preferred == "easyocr" or preferred == "paddle":
            import easyocr
            print(f"正在初始化 EasyOCR（{device}，首次运行可能较慢）...")
            if OCR_USE_GPU and not use_gpu:
                print("  提示：未检测到 CUDA，已回退 CPU。")
            OcrEngine._easy_reader = easyocr.Reader(OCR_LANG, gpu=use_gpu)
            OcrEngine._backend = "easyocr"
            return

        raise RuntimeError(f"未知 OCR_BACKEND: {preferred}")

    @classmethod
    def using_gpu(cls) -> bool:
        return bool(cls._using_gpu)

    @classmethod
    def backend_name(cls) -> str:
        return cls._backend or OCR_BACKEND

    def warmup(self) -> None:
        """预加载 OCR 模型（不执行识别）"""
        self._init_backend()

    def _read_paddle(self, img_bgr: np.ndarray) -> List[Tuple[List[List[float]], str, float]]:
        engine = OcrEngine._paddle
        raw = None
        if hasattr(engine, "ocr"):
            try:
                raw = engine.ocr(img_bgr, cls=True)
            except TypeError:
                raw = engine.ocr(img_bgr)
        if raw is None and hasattr(engine, "predict"):
            raw = engine.predict(img_bgr)
        return self._normalize_paddle_results(raw)

    @staticmethod
    def _normalize_paddle_results(
        raw,
    ) -> List[Tuple[List[List[float]], str, float]]:
        """兼容 PaddleOCR 2.x / 3.x 多种返回格式"""
        if raw is None:
            return []

        results: List[Tuple[List[List[float]], str, float]] = []

        def append_line(box, text: str, conf: float = 1.0) -> None:
            text = str(text).strip()
            if not text:
                return
            bbox = [[float(p[0]), float(p[1])] for p in box]
            results.append((bbox, text, float(conf)))

        # PaddleOCR 3.x predict：结果对象带 rec_texts / rec_polys
        if raw and not isinstance(raw[0], (list, tuple)):
            for res in raw:
                texts = getattr(res, "rec_texts", None)
                polys = getattr(res, "rec_polys", None)
                scores = getattr(res, "rec_scores", None)
                if texts is not None and polys is not None:
                    for i, text in enumerate(texts):
                        conf = float(scores[i]) if scores is not None and i < len(scores) else 1.0
                        append_line(polys[i], text, conf)
                    continue
                if hasattr(res, "json"):
                    data = res.json()
                    texts = data.get("rec_texts")
                    polys = data.get("rec_polys")
                    scores = data.get("rec_scores")
                    if texts and polys:
                        for i, text in enumerate(texts):
                            conf = float(scores[i]) if scores and i < len(scores) else 1.0
                            append_line(polys[i], text, conf)
            return results

        # PaddleOCR 2.x：[[[box, (text, conf)], ...], ...]
        lines = raw[0] if raw and raw[0] is not None else raw or []
        if lines and isinstance(lines[0], (list, tuple)) and len(lines[0]) == 2:
            first = lines[0]
            if isinstance(first[1], (list, tuple)):
                for item in lines:
                    if not item or len(item) < 2:
                        continue
                    box, rec = item[0], item[1]
                    text = rec[0] if isinstance(rec, (list, tuple)) else str(rec)
                    conf = float(rec[1]) if isinstance(rec, (list, tuple)) and len(rec) > 1 else 1.0
                    append_line(box, text, conf)
        return results

    def _read_easyocr(self, img_bgr: np.ndarray) -> List[Tuple[List[List[float]], str, float]]:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return OcrEngine._easy_reader.readtext(rgb)

    def read(
        self, image: Union[Image.Image, np.ndarray]
    ) -> List[Tuple[List[List[float]], str, float]]:
        self._init_backend()
        img_bgr = _image_to_bgr(image)
        if OcrEngine._backend == "paddle":
            return self._read_paddle(img_bgr)
        return self._read_easyocr(img_bgr)

    def read_text_lines(self, image: Union[Image.Image, np.ndarray]) -> List[str]:
        results = self.read(image)
        return [text.strip() for _, text, _ in results if text.strip()]

    def find_text_center(
        self,
        results: List[Tuple[List[List[float]], str, float]],
        keywords: List[str],
        region: ScreenRegion,
    ) -> Optional[Tuple[int, int]]:
        candidates: List[Tuple[float, int, int]] = []
        for bbox, text, conf in results:
            norm = normalize_text(text)
            for kw in keywords:
                if kw in norm or norm in kw:
                    cx, cy = bbox_center(bbox)
                    screen_x = int(region.x + cx)
                    screen_y = int(region.y + cy)
                    candidates.append((conf, screen_x, screen_y))
                    break
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1], candidates[0][2]
