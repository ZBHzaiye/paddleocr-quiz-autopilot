"""
主程序调度模块：考试 / 刷题 / 竞赛模式。

exam：1 轮，题库快路径，不写题库，答完 sleep + 画面差分等待跳题。
practice + collect：多轮，仅新题入库。
practice + overwrite：多轮，每题采绿后覆盖题库。
competition：只查题库、终端打印答案，不点击；题号变化后识别下一题。
"""

import random
import sys
import time
from typing import Callable, List, Literal, Optional, Tuple

import cv2
import numpy as np
import pyautogui
from PIL import Image

from calibrator import ScreenRegion, load_or_calibrate_region
from color_detector import ColorDetector
from config import (
    CLICK_DELAY_MAX,
    CLICK_DELAY_MIN,
    COMPETITION_QNUM_TIMEOUT_S,
    CONTINUE_PRACTICE_POS,
    CONTINUE_PRACTICE_REL_POS,
    EXAM_POST_ANSWER_MULTI_SLEEP_S,
    EXAM_POST_ANSWER_SLEEP_S,
    GREEN_PRACTICE_MULTI_TIMEOUT_MS,
    GREEN_PRACTICE_SINGLE_TIMEOUT_MS,
    GREEN_MULTI_TIMEOUT_MS,
    GREEN_SINGLE_TIMEOUT_MS,
    INITIAL_CAPTURE_SLEEP_S,
    MIN_OPTIONS_SINGLE_MULTI,
    PK_CLICK_DELAY_S,
    PK_DEBUG_SAVE_SCREENSHOTS,
    PK_DEBUG_SCREENSHOT_COUNT,
    PK_MIN_OPTIONS_TO_SCROLL,
    PK_OPTION_AREA_BOTTOM,
    PK_OPTION_AREA_TOP,
    PK_POST_ANSWER_SLEEP_S,
    PK_QUESTION_TIMEOUT_S,
    PK_SCROLL_AMOUNT,
    PK_SCROLL_PAUSE_S,
    POST_ANSWER_MULTI_SLEEP_S,
    POST_ANSWER_SLEEP_S,
    POST_CONTINUE_SLEEP_S,
    PRACTICE_ROUNDS,
    PRACTICE_TIKU_MODE,
    PYAUTOGUI_FAILSAFE,
    PYAUTOGUI_PAUSE,
    QUESTION_COUNT,
    QUESTION_NUM_POLL_INTERVAL_S,
    QUESTION_NUM_POLL_TIMEOUT_S,
    RETRY_SAME_QUESTION_SLEEP_S,
    RUN_MODE,
    SUBMIT_BUTTON_POS,
    SUBMIT_BUTTON_REL_POS,
    TIKU_PATH,
)
from ocr_engine import (
    OcrEngine,
    OptionInfo,
    QuestionInfo,
    bbox_bottom,
    bbox_center,
    extract_question_number,
    is_clickable_option_text,
    is_finish_screen,
    is_valid_answer_for_save,
    match_answers_to_unique_indices,
    match_option_by_answer,
    normalize_question_key,
    parse_question_and_options,
    peek_question_number,
    read_option_text_from_bgr,
    refine_options_if_needed,
)
from screen_watcher import (
    capture_bgr,
    frame_fingerprint,
    wait_for_change_then_stable,
)
from tiku import TikuStore

TikuMode = Literal["exam", "collect", "overwrite"]


# ---------------------------------------------------------------------------
# 屏幕截屏与鼠标操作
# ---------------------------------------------------------------------------


def random_sleep() -> None:
    if CLICK_DELAY_MAX > 0:
        time.sleep(random.uniform(CLICK_DELAY_MIN, CLICK_DELAY_MAX))


def capture_region_pil(region: ScreenRegion) -> Image.Image:
    return pyautogui.screenshot(region=region.as_tuple())


def make_capture_fn(region: ScreenRegion) -> Callable[[], Image.Image]:
    return lambda: capture_region_pil(region)


def rel_to_screen_pos(region: ScreenRegion, rel: Tuple[float, float]) -> Tuple[int, int]:
    rx, ry = rel
    return (
        region.x + int(region.width * rx),
        region.y + int(region.height * ry),
    )


def submit_screen_pos(region: ScreenRegion) -> Tuple[int, int]:
    if SUBMIT_BUTTON_POS:
        return SUBMIT_BUTTON_POS
    return rel_to_screen_pos(region, SUBMIT_BUTTON_REL_POS)


def continue_practice_screen_pos(region: ScreenRegion) -> Tuple[int, int]:
    if CONTINUE_PRACTICE_POS:
        return CONTINUE_PRACTICE_POS
    return rel_to_screen_pos(region, CONTINUE_PRACTICE_REL_POS)


def click_at_screen(x: int, y: int, use_delay: bool = True) -> None:
    if use_delay:
        random_sleep()
    pyautogui.click(x, y)


def click_bbox_in_region(
    bbox: List[List[float]],
    region: ScreenRegion,
    use_delay: bool = True,
) -> None:
    cx, cy = bbox_center(bbox)
    click_at_screen(int(region.x + cx), int(region.y + cy), use_delay=use_delay)


def click_submit_button(region: ScreenRegion) -> None:
    sx, sy = submit_screen_pos(region)
    click_at_screen(sx, sy, use_delay=False)
    print("  已点击提交/确认按钮")


def click_continue_practice(region: ScreenRegion) -> None:
    sx, sy = continue_practice_screen_pos(region)
    click_at_screen(sx, sy, use_delay=False)
    print(f"  已点击继续练习 ({sx}, {sy})")


def first_clickable_option_index(options: List[OptionInfo]) -> Optional[int]:
    for i, opt in enumerate(options):
        if is_clickable_option_text(opt.text):
            return i
    return None


def click_options_by_indices(
    indices: List[int],
    options: List[OptionInfo],
    region: ScreenRegion,
) -> None:
    for idx in indices:
        opt = options[idx]
        click_bbox_in_region(opt.bbox, region, use_delay=False)
        print(f"  已点击选项: {opt.text}")


def resolve_tiku_mode() -> TikuMode:
    if RUN_MODE in ("exam", "competition", "pk"):
        return "exam"
    if PRACTICE_TIKU_MODE == "overwrite":
        return "overwrite"
    return "collect"


def is_competition_mode() -> bool:
    return RUN_MODE == "competition"


def is_pk_mode() -> bool:
    return RUN_MODE == "pk"


def use_fast_tiku_path(tiku_mode: TikuMode) -> bool:
    return tiku_mode in ("exam", "collect")


def should_save_after_green(tiku_mode: TikuMode, had_tiku_hit: bool) -> bool:
    if tiku_mode == "exam":
        return False
    if tiku_mode == "overwrite":
        return True
    return not had_tiku_hit


def post_answer_sleep_s(tiku_mode: TikuMode, qtype: str) -> float:
    is_multi = qtype == "multi"
    if tiku_mode == "exam":
        return EXAM_POST_ANSWER_MULTI_SLEEP_S if is_multi else EXAM_POST_ANSWER_SLEEP_S
    return POST_ANSWER_MULTI_SLEEP_S if is_multi else POST_ANSWER_SLEEP_S


def green_timeouts(tiku_mode: TikuMode) -> Tuple[int, int]:
    if tiku_mode == "overwrite":
        return GREEN_PRACTICE_SINGLE_TIMEOUT_MS, GREEN_PRACTICE_MULTI_TIMEOUT_MS
    return GREEN_SINGLE_TIMEOUT_MS, GREEN_MULTI_TIMEOUT_MS


def wait_for_next_question(
    capture_fn: Callable[[], Image.Image],
    reference_bgr: np.ndarray,
    qtype: str,
    tiku_mode: TikuMode,
    ocr: OcrEngine,
    last_question_num: Optional[int],
) -> None:
    """答完后 sleep → 画面差分 → 题号变化确认"""
    time.sleep(post_answer_sleep_s(tiku_mode, qtype))
    ref_fp = frame_fingerprint(reference_bgr)
    wait_for_change_then_stable(
        capture_fn,
        ref_fp,
        timeout_s=QUESTION_NUM_POLL_TIMEOUT_S,
    )
    if last_question_num is None:
        return

    deadline = time.time() + QUESTION_NUM_POLL_TIMEOUT_S
    while time.time() < deadline:
        bgr = capture_bgr(capture_fn)
        qnum = peek_question_number(ocr, bgr)
        if qnum is not None and qnum > last_question_num:
            return
        time.sleep(QUESTION_NUM_POLL_INTERVAL_S)


def wait_for_competition_advance(
    capture_fn: Callable[[], Image.Image],
    ocr: OcrEngine,
    answered_qnum: Optional[int],
    answered_key: str,
) -> None:
    """竞赛模式：等你手动点完，轮询题号/题干变化"""
    deadline = time.time() + COMPETITION_QNUM_TIMEOUT_S
    while time.time() < deadline:
        bgr = capture_bgr(capture_fn)
        qnum = peek_question_number(ocr, bgr)
        if answered_qnum is not None and qnum is not None and qnum > answered_qnum:
            return
        if answered_qnum is None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            results = ocr.read(Image.fromarray(rgb))
            info = parse_question_and_options(results, bgr=bgr, quiet=True)
            if info.question_key and info.question_key != answered_key:
                return
        time.sleep(QUESTION_NUM_POLL_INTERVAL_S)


QTYPE_LABELS = {
    "single": "单选",
    "multi": "多选",
    "judge": "判断",
}


def format_competition_answers(answers: List[str]) -> str:
    return "  ".join(f"{i}.{a}" for i, a in enumerate(answers, 1))


def print_competition_line(
    progress: int,
    total: int,
    qnum: Optional[int],
    qtype: str,
    answers: Optional[List[str]],
) -> None:
    label = QTYPE_LABELS.get(qtype, qtype)
    num_part = f"第 {qnum} 题" if qnum is not None else f"第 {progress} 题"
    print(f"--- 第 {progress}/{total} 题 ---")
    if answers:
        print(f"【{num_part} · {label}】{format_competition_answers(answers)}")
    else:
        print(f"【{num_part} · {label}】题库未命中")


def is_ready_to_answer(
    info: QuestionInfo,
    last_question_num: Optional[int],
    last_question_key: Optional[str],
) -> Tuple[bool, str]:
    """过渡帧拦截：题号须前进，单选/多选选项数须足够"""
    qnum = extract_question_number(info.question_text)
    if last_question_num is not None:
        if qnum is not None:
            if qnum <= last_question_num:
                return False, f"题号未前进（仍第 {qnum} 题，上一题第 {last_question_num} 题）"
        elif (
            last_question_key
            and info.question_key == last_question_key
        ):
            return False, "仍在同一题（无题号）"
    if info.qtype in ("single", "multi") and len(info.options) < MIN_OPTIONS_SINGLE_MULTI:
        return False, f"选项数不足（{len(info.options)}/{MIN_OPTIONS_SINGLE_MULTI}），继续等待"
    return True, ""


def save_answers_to_tiku(
    tiku: TikuStore,
    question_key: str,
    answers: List[str],
    *,
    overwrite: bool,
) -> None:
    if not answers:
        return
    saved_key = tiku.put_answers(question_key, answers)
    tiku.save()
    verb = "已覆盖题库" if overwrite else "已存入题库"
    if saved_key != normalize_question_key(question_key):
        print(f"  {verb}（合并到已有 key，当前共 {tiku.count()} 题）")
    else:
        print(f"  {verb}（当前共 {tiku.count()} 题）")


def option_text_after_green(
    ocr: OcrEngine,
    bgr: np.ndarray,
    opt: OptionInfo,
) -> str:
    text = opt.text.strip()
    if is_valid_answer_for_save(text, from_green=True):
        return text
    return read_option_text_from_bgr(ocr, bgr, opt)


# ---------------------------------------------------------------------------
# 答题处理
# ---------------------------------------------------------------------------


def click_single_from_tiku(
    info: QuestionInfo,
    region: ScreenRegion,
    tiku: TikuStore,
) -> Tuple[bool, bool]:
    found = tiku.find_answers(info.question_key, info.options)
    if not found:
        return False, False
    _, answers = found
    print(f"  题库命中，答案: {answers}")
    opt = match_option_by_answer(info.options, answers[0])
    if not opt:
        print("  警告：题库答案与当前选项不匹配")
        return False, True
    click_bbox_in_region(opt.bbox, region, use_delay=False)
    print(f"  已点击选项: {opt.text}")
    return True, True


def click_multi_from_tiku(
    info: QuestionInfo,
    region: ScreenRegion,
    tiku: TikuStore,
) -> Tuple[bool, bool]:
    found = tiku.find_answers(info.question_key, info.options)
    if not found:
        return False, False
    _, answers = found
    print(f"  题库命中，答案: {answers}")
    indices = match_answers_to_unique_indices(info.options, answers)
    if indices is not None and len(indices) == len(answers):
        click_options_by_indices(indices, info.options, region)
        click_submit_button(region)
        return True, True
    clicked = 0
    for answer in answers:
        opt = match_option_by_answer(info.options, answer)
        if opt and is_clickable_option_text(opt.text):
            click_bbox_in_region(opt.bbox, region, use_delay=False)
            print(f"  已点击选项: {opt.text}")
            clicked += 1
    if clicked >= len(answers):
        click_submit_button(region)
        return True, True
    print("  警告：题库路径未成功")
    return False, True


def handle_single_choice(
    info: QuestionInfo,
    region: ScreenRegion,
    tiku: TikuStore,
    capture_fn: Callable[[], Image.Image],
    ocr: OcrEngine,
    tiku_mode: TikuMode,
) -> bool:
    if not info.options:
        print("  错误：未识别到选项，跳过本题")
        return False

    label = "判断" if info.qtype == "judge" else "单选"
    print(f"  [{label}] 题干: {info.question_text[:60]}...")

    def grab_bgr() -> np.ndarray:
        return capture_bgr(capture_fn)

    single_timeout, _ = green_timeouts(tiku_mode)

    if use_fast_tiku_path(tiku_mode):
        clicked, had_hit = click_single_from_tiku(info, region, tiku)
        if clicked:
            print("  题库命中（快路径）")
            return True
        if had_hit:
            print("  按新题处理（题库匹配失败）")

    had_tiku_hit = False
    clicked, had_tiku_hit = click_single_from_tiku(info, region, tiku)
    if not clicked:
        print("  点击首项并轮询绿色高亮...")
        guess_idx = first_clickable_option_index(info.options)
        if guess_idx is None:
            print("  错误：无有效选项可点击")
            return False
        click_bbox_in_region(info.options[guess_idx].bbox, region, use_delay=False)

    green_idx = ColorDetector.wait_for_greenest_option(
        grab_bgr, info.options, timeout_ms=single_timeout
    )
    if green_idx < 0:
        print("  错误：未能通过颜色识别正确答案")
        return False

    bgr = grab_bgr()
    correct_text = option_text_after_green(ocr, bgr, info.options[green_idx])
    if not is_valid_answer_for_save(correct_text, from_green=True):
        print(f"  错误：绿色答案无效（「{correct_text}」）")
        return False

    print(f"  识别到正确答案: {correct_text}")
    if should_save_after_green(tiku_mode, had_tiku_hit):
        save_answers_to_tiku(
            tiku,
            info.question_key,
            [correct_text],
            overwrite=(tiku_mode == "overwrite"),
        )
    elif tiku_mode == "exam":
        print("  （考试模式，不写入题库）")
    return True


def handle_multi_choice(
    info: QuestionInfo,
    region: ScreenRegion,
    tiku: TikuStore,
    capture_fn: Callable[[], Image.Image],
    ocr: OcrEngine,
    tiku_mode: TikuMode,
) -> bool:
    if not info.options:
        print("  错误：未识别到选项，跳过本题")
        return False

    print(f"  [多选] 题干: {info.question_text[:60]}...")

    def grab_bgr() -> np.ndarray:
        return capture_bgr(capture_fn)

    _, multi_timeout = green_timeouts(tiku_mode)

    if use_fast_tiku_path(tiku_mode):
        clicked, had_hit = click_multi_from_tiku(info, region, tiku)
        if clicked:
            print("  题库命中（快路径）")
            return True
        if had_hit:
            print("  按新题处理（题库匹配失败）")

    had_tiku_hit = False
    clicked, had_tiku_hit = click_multi_from_tiku(info, region, tiku)
    if not clicked:
        print("  盲猜首项并提交，轮询绿色高亮...")
        guess_idx = first_clickable_option_index(info.options)
        if guess_idx is None:
            print("  错误：无有效选项可点击")
            return False
        click_bbox_in_region(info.options[guess_idx].bbox, region, use_delay=False)
        click_submit_button(region)

    green_indices = ColorDetector.wait_for_all_green_options(
        grab_bgr, info.options, timeout_ms=multi_timeout
    )
    if not green_indices:
        print("  错误：未能识别变绿选项")
        return False

    bgr = grab_bgr()
    seen: set = set()
    green_texts: List[str] = []
    for i in green_indices:
        if i in seen:
            continue
        seen.add(i)
        text = option_text_after_green(ocr, bgr, info.options[i])
        if is_valid_answer_for_save(text, from_green=True):
            green_texts.append(text)

    if not green_texts:
        print("  错误：变绿选项文本无效")
        return False

    print(f"  识别到正确答案: {green_texts}")
    if should_save_after_green(tiku_mode, had_tiku_hit):
        save_answers_to_tiku(
            tiku,
            info.question_key,
            green_texts,
            overwrite=(tiku_mode == "overwrite"),
        )
    elif tiku_mode == "exam":
        print("  （考试模式，不写入题库）")
    return True


def process_question(
    info: QuestionInfo,
    region: ScreenRegion,
    tiku: TikuStore,
    capture_fn: Callable[[], Image.Image],
    ocr: OcrEngine,
    tiku_mode: TikuMode,
) -> bool:
    if info.qtype in ("single", "judge"):
        return handle_single_choice(
            info, region, tiku, capture_fn, ocr, tiku_mode
        )
    if info.qtype == "multi":
        return handle_multi_choice(
            info, region, tiku, capture_fn, ocr, tiku_mode
        )
    return False


def ocr_and_parse(
    ocr: OcrEngine,
    bgr: np.ndarray,
    tiku_mode: TikuMode,
    tiku: Optional[TikuStore] = None,
    *,
    quiet: bool = False,
) -> tuple:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    results = ocr.read(pil)
    info = parse_question_and_options(results, bgr=bgr, quiet=quiet)
    if info.options and tiku_mode != "exam" and tiku is not None:
        info = refine_options_if_needed(ocr, bgr, info, tiku)
    return results, info


def run_competition_loop(
    region: ScreenRegion,
    tiku: TikuStore,
    ocr: OcrEngine,
) -> None:
    capture_fn = make_capture_fn(region)
    answered = 0
    first_capture = True
    last_question_num: Optional[int] = None
    last_question_key: Optional[str] = None

    while answered < QUESTION_COUNT:
        if first_capture:
            time.sleep(INITIAL_CAPTURE_SLEEP_S)
            first_capture = False

        bgr = capture_bgr(capture_fn)

        try:
            results, info = ocr_and_parse(
                ocr, bgr, "exam", tiku=None, quiet=True
            )
        except Exception:
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        if is_finish_screen(results):
            print("【竞赛结束】")
            break

        if info.qtype == "unknown" or not info.options:
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        ready, _ = is_ready_to_answer(info, last_question_num, last_question_key)
        if not ready:
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        qnum = extract_question_number(info.question_text)
        found = tiku.find_answers(info.question_key, info.options)
        answers = list(found[1]) if found else None
        print_competition_line(
            answered + 1, QUESTION_COUNT, qnum, info.qtype, answers
        )

        advance_qnum = qnum
        wait_for_competition_advance(
            capture_fn, ocr, advance_qnum, info.question_key
        )
        last_question_num = qnum if qnum is not None else last_question_num
        last_question_key = info.question_key
        answered += 1


def run_question_loop(
    region: ScreenRegion,
    tiku: TikuStore,
    ocr: OcrEngine,
    tiku_mode: TikuMode,
) -> None:
    capture_fn = make_capture_fn(region)
    answered = 0
    first_capture = True
    last_question_num: Optional[int] = None
    last_question_key: Optional[str] = None

    while answered < QUESTION_COUNT:
        print(f"\n--- 第 {answered + 1}/{QUESTION_COUNT} 题 ---")

        if first_capture:
            time.sleep(INITIAL_CAPTURE_SLEEP_S)
            first_capture = False

        bgr = capture_bgr(capture_fn)

        try:
            results, info = ocr_and_parse(ocr, bgr, tiku_mode, tiku)
        except Exception as e:
            print(f"  OCR 失败: {e}")
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        if is_finish_screen(results):
            print("  检测到练习结束页面。")
            break

        if info.qtype == "unknown":
            print("  未识别题型，继续等待...")
            print(f"  OCR 片段: {' '.join(t for _, t, _ in results)[:100]}...")
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        if not info.options:
            print("  未识别到选项，继续等待...")
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        ready, reason = is_ready_to_answer(info, last_question_num, last_question_key)
        if not ready:
            print(f"  {reason}")
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        qnum = extract_question_number(info.question_text)
        print(f"  识别到 {len(info.options)} 个选项: {[o.text[:20] for o in info.options]}")
        success = process_question(
            info, region, tiku, capture_fn, ocr, tiku_mode
        )
        if success:
            last_question_num = qnum if qnum is not None else last_question_num
            last_question_key = info.question_key
            answered += 1
            wait_for_next_question(
                capture_fn, bgr, info.qtype, tiku_mode, ocr, last_question_num
            )
        else:
            print("  本题未成功完成，将重试当前题...")
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)


# ---------------------------------------------------------------------------
# PK 模式
# ---------------------------------------------------------------------------


def pk_needs_scroll(info: QuestionInfo) -> bool:
    """选项数不足时需要滚动"""
    return len(info.options) < PK_MIN_OPTIONS_TO_SCROLL


def pk_scroll_in_option_area(region: ScreenRegion) -> None:
    """在选项区域中心做一次向下滑动"""
    cx = region.x + region.width // 2
    cy = region.y + int(region.height * (PK_OPTION_AREA_TOP + PK_OPTION_AREA_BOTTOM) / 2)
    pyautogui.moveTo(cx, cy)
    time.sleep(0.05)
    pyautogui.scroll(PK_SCROLL_AMOUNT)
    time.sleep(PK_SCROLL_PAUSE_S)


def pk_scroll_and_recapture(
    region: ScreenRegion,
    capture_fn: Callable[[], Image.Image],
    ocr: OcrEngine,
    original_info: QuestionInfo,
) -> Optional[QuestionInfo]:
    """在选项区域滑动后重新截屏解析，保留原始题干"""
    pk_scroll_in_option_area(region)

    bgr = capture_bgr(capture_fn)
    try:
        _, new_info = ocr_and_parse(ocr, bgr, "exam", tiku=None, quiet=True)
    except Exception:
        return None

    if not new_info.options:
        return None

    return QuestionInfo(
        qtype=original_info.qtype if original_info.qtype != "unknown" else new_info.qtype,
        question_text=original_info.question_text,
        question_key=original_info.question_key,
        options=new_info.options,
    )


def pk_try_click(
    info: QuestionInfo,
    answers: List[str],
    region: ScreenRegion,
) -> bool:
    """尝试点击题库答案对应的选项，返回是否成功点击"""
    if info.qtype in ("single", "judge"):
        opt = match_option_by_answer(info.options, answers[0])
        if opt:
            time.sleep(PK_CLICK_DELAY_S)
            click_bbox_in_region(opt.bbox, region, use_delay=False)
            print(f"  已点击: {opt.text}")
            return True
        return False

    indices = match_answers_to_unique_indices(info.options, answers)
    if indices and len(indices) == len(answers):
        time.sleep(PK_CLICK_DELAY_S)
        for idx in indices:
            click_bbox_in_region(info.options[idx].bbox, region, use_delay=False)
            print(f"  已点击: {info.options[idx].text}")
        click_submit_button(region)
        return True

    clicked = 0
    time.sleep(PK_CLICK_DELAY_S)
    for answer in answers:
        opt = match_option_by_answer(info.options, answer)
        if opt:
            click_bbox_in_region(opt.bbox, region, use_delay=False)
            print(f"  已点击: {opt.text}")
            clicked += 1
    if clicked > 0:
        click_submit_button(region)
        return True
    return False


def pk_wait_question_change(
    capture_fn: Callable[[], Image.Image],
    reference_bgr: np.ndarray,
    timeout_s: float,
) -> None:
    """等待画面发生明显变化（题目切换）"""
    ref_fp = frame_fingerprint(reference_bgr)
    wait_for_change_then_stable(capture_fn, ref_fp, timeout_s=timeout_s)


def _pk_save_debug_screenshot(bgr: np.ndarray, tag: str) -> None:
    """保存调试截图到 debug/ 文件夹"""
    from pathlib import Path
    debug_dir = Path(__file__).resolve().parent / "debug"
    debug_dir.mkdir(exist_ok=True)
    filename = debug_dir / f"pk_{tag}.png"
    cv2.imwrite(str(filename), bgr)
    print(f"  [调试] 截图已保存: {filename}")


def _pk_is_same_question(
    key: str,
    last_key: Optional[str],
    options: List["OptionInfo"],
    last_options: Optional[List[str]],
) -> bool:
    """判断是否仍是同一题（避免过渡帧重复计数）"""
    if not last_key:
        return False
    if key == last_key:
        return True
    from ocr_engine import fuzzy_similarity, normalize_text_for_fuzzy
    if fuzzy_similarity(key, last_key) > 0.80:
        return True
    if last_options and options:
        cur_texts = {normalize_text_for_fuzzy(o.text) for o in options if o.text.strip()}
        overlap = sum(1 for t in last_options if t in cur_texts)
        if overlap >= len(cur_texts) and len(cur_texts) <= len(last_options):
            return True
    return False


def _pk_handle_answer(
    info: QuestionInfo,
    answers: List[str],
    region: ScreenRegion,
    capture_fn: Callable[[], Image.Image],
    ocr: OcrEngine,
    tiku: TikuStore,
) -> None:
    """题库命中后尝试点击，必要时滚动后重试"""
    clicked = pk_try_click(info, answers, region)
    if clicked:
        return

    if pk_needs_scroll(info):
        print("  答案未在可见选项中，滚动查找...")
        scroll_info = pk_scroll_and_recapture(region, capture_fn, ocr, info)
        if scroll_info:
            pk_try_click(scroll_info, answers, region)
            return

    print("  答案未匹配到可见选项，随机选择")
    time.sleep(PK_CLICK_DELAY_S)
    click_bbox_in_region(info.options[0].bbox, region, use_delay=False)


def _pk_handle_miss(
    info: QuestionInfo,
    region: ScreenRegion,
    capture_fn: Callable[[], Image.Image],
    ocr: OcrEngine,
    tiku: TikuStore,
) -> None:
    """题库未命中时：选项不足则滚动再查，否则随机选"""
    if pk_needs_scroll(info):
        print("  选项不完整，滚动后重新查库...")
        scroll_info = pk_scroll_and_recapture(region, capture_fn, ocr, info)
        if scroll_info:
            found = tiku.find_answers(scroll_info.question_key, scroll_info.options)
            if found:
                _, answers = found
                print(f"  滚动后题库命中: {answers}")
                pk_try_click(scroll_info, answers, region)
                return
            info = scroll_info

    print("  题库未命中，随机选择第一项")
    time.sleep(PK_CLICK_DELAY_S)
    click_bbox_in_region(info.options[0].bbox, region, use_delay=False)


def run_pk_loop(
    region: ScreenRegion,
    tiku: TikuStore,
    ocr: OcrEngine,
) -> None:
    """PK 模式主循环：查题库自动答题，Ctrl+C 停止"""
    capture_fn = make_capture_fn(region)
    answered = 0
    last_question_key: Optional[str] = None
    last_option_texts: Optional[List[str]] = None
    debug_screenshots_saved = 0
    empty_count = 0

    print("PK 模式启动，按 Ctrl+C 停止...")
    time.sleep(INITIAL_CAPTURE_SLEEP_S)

    while True:
        bgr = capture_bgr(capture_fn)

        if PK_DEBUG_SAVE_SCREENSHOTS and debug_screenshots_saved < PK_DEBUG_SCREENSHOT_COUNT:
            _pk_save_debug_screenshot(bgr, f"capture_{debug_screenshots_saved}")
            debug_screenshots_saved += 1

        try:
            results, info = ocr_and_parse(ocr, bgr, "exam", tiku=None, quiet=True)
        except Exception:
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        if is_finish_screen(results):
            print("【PK 结束】")
            break

        if not info.options:
            empty_count += 1
            if empty_count == 1:
                ocr_text = " ".join(t for _, t, _ in results)[:80]
                print(f"  等待题目加载... OCR: {ocr_text}")
            if empty_count % 30 == 0:
                print(f"  仍在等待（已重试 {empty_count} 次）...")
            time.sleep(0.3)
            continue

        empty_count = 0

        if len(info.question_key) < 5:
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        if _pk_is_same_question(info.question_key, last_question_key,
                               info.options, last_option_texts):
            time.sleep(RETRY_SAME_QUESTION_SLEEP_S)
            continue

        answered += 1
        qtype_label = QTYPE_LABELS.get(info.qtype, "未知")
        print(f"\n--- PK 第 {answered} 题 [{qtype_label}] ---")
        print(f"  题干: {info.question_text[:60]}...")
        print(f"  选项({len(info.options)}): {[o.text[:15] for o in info.options]}")

        found = tiku.find_answers(info.question_key, info.options)

        if found:
            _, answers = found
            if info.qtype == "unknown":
                info = QuestionInfo(
                    qtype="multi" if len(answers) > 1 else "single",
                    question_text=info.question_text,
                    question_key=info.question_key,
                    options=info.options,
                )
            print(f"  题库命中: {answers}")
            _pk_handle_answer(info, answers, region, capture_fn, ocr, tiku)
        else:
            _pk_handle_miss(info, region, capture_fn, ocr, tiku)

        last_question_key = info.question_key
        from ocr_engine import normalize_text_for_fuzzy
        last_option_texts = [normalize_text_for_fuzzy(o.text) for o in info.options]
        time.sleep(PK_POST_ANSWER_SLEEP_S)
        ref_bgr = capture_bgr(capture_fn)
        pk_wait_question_change(capture_fn, ref_bgr, PK_QUESTION_TIMEOUT_S)


def main() -> None:
    pyautogui.FAILSAFE = PYAUTOGUI_FAILSAFE
    pyautogui.PAUSE = PYAUTOGUI_PAUSE

    tiku_mode = resolve_tiku_mode()
    is_practice = RUN_MODE == "practice"
    is_competition = is_competition_mode()
    is_pk = is_pk_mode()

    print("=" * 50)
    print("自动答题与题库收集脚本")
    if is_pk:
        print("运行模式: pk（PK 对战，自动查库答题）")
    elif is_competition:
        print("运行模式: competition（仅打印答案，不自动点击）")
    else:
        print(f"运行模式: {RUN_MODE}" + (f" / 题库策略: {PRACTICE_TIKU_MODE}" if is_practice else "（不写题库）"))
    print(f"题库路径: {TIKU_PATH}")
    if not is_pk:
        print(f"每轮答题数: {QUESTION_COUNT}")
    if is_practice:
        print(f"刷题轮数: {PRACTICE_ROUNDS}")
    if tiku_mode == "exam" and not is_competition and not is_pk:
        print(f"答后等待: 单选 {EXAM_POST_ANSWER_SLEEP_S}s / 多选 {EXAM_POST_ANSWER_MULTI_SLEEP_S}s")
    print("按 Ctrl+C 可随时安全退出")
    print("=" * 50)

    tiku = TikuStore(TIKU_PATH)
    print(f"已加载题库，共 {tiku.count()} 题")

    try:
        region = load_or_calibrate_region(skip_recalibrate_prompt=(is_practice or is_pk))
        if not is_competition and not is_pk:
            print(f"确认按钮坐标: {submit_screen_pos(region)}")
            print(f"继续练习坐标: {continue_practice_screen_pos(region)}")
        ocr = OcrEngine()
        ocr.warmup()
        gpu_label = "GPU" if OcrEngine.using_gpu() else "CPU"
        print(f"OCR 后端: {OcrEngine.backend_name()} ({gpu_label})")

        if is_pk:
            run_pk_loop(region, tiku, ocr)
        elif is_competition:
            run_competition_loop(region, tiku, ocr)
        elif is_practice:
            for round_idx in range(1, PRACTICE_ROUNDS + 1):
                print(f"\n{'=' * 50}")
                print(f"刷题第 {round_idx}/{PRACTICE_ROUNDS} 轮")
                print("=" * 50)
                run_question_loop(region, tiku, ocr, tiku_mode)
                if round_idx < PRACTICE_ROUNDS:
                    print("\n本轮结束，点击继续练习...")
                    time.sleep(POST_ANSWER_SLEEP_S)
                    click_continue_practice(region)
                    time.sleep(POST_CONTINUE_SLEEP_S)
        else:
            run_question_loop(region, tiku, ocr, tiku_mode)

        print("\n全部题目处理完成。")
        if is_practice:
            tiku.save()

    except KeyboardInterrupt:
        print("\n用户中断（Ctrl+C），正在保存题库...")
        tiku.save()
        print(f"题库已保存，共 {tiku.count()} 题")
        sys.exit(0)


if __name__ == "__main__":
    main()
