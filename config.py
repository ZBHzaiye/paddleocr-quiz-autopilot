"""
配置模块：存放所有可调常量，不含业务逻辑。
修改 HSV 阈值、按钮关键词、循环题数等只需编辑本文件。
"""

import re
from pathlib import Path
from typing import Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# 路径
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
TIKU_PATH = SCRIPT_DIR / "tiku.json"
REGION_PATH = SCRIPT_DIR / "region.json"

# ---------------------------------------------------------------------------
# 运行模式
# ---------------------------------------------------------------------------

# exam：考试模式，只跑 1 轮，题库快路径，不写题库
# practice：刷题模式，可多轮，结束页自动点「继续练习」
# competition：竞赛模式，只查题库并在终端打印答案，不自动点击
RUN_MODE = "competition"  # exam | practice | competition | pk

# 竞赛模式：等你手动点完、题号前进的最长等待（秒）
COMPETITION_QNUM_TIMEOUT_S = 120.0

# PK 模式
PK_POST_ANSWER_SLEEP_S = 0        # 答题后等待跳题（秒）
PK_QUESTION_TIMEOUT_S = 15.0           # 等待题目切换的最长超时（秒）
PK_SCROLL_AMOUNT = -50                # 滚动量（负数=向下）
PK_SCROLL_PAUSE_S = 0.4                # 滚动后等待稳定（秒）
PK_CLICK_DELAY_S = 0.01           # 点击选项前的等待（秒），可调
PK_QUESTION_AREA_TOP = 0.20            # 题干区域起始（占截图高度比例）
PK_QUESTION_AREA_BOTTOM = 0.35         # 题干区域结束 / 选项区域起始
PK_OPTION_AREA_TOP = 0.35              # 选项区域起始（占截图高度比例）
PK_OPTION_AREA_BOTTOM = 0.70           # 选项区域结束（占截图高度比例）
PK_MIN_OPTIONS_TO_SCROLL = 4           # 选项少于此数时尝试滚动
PK_DEBUG_SAVE_SCREENSHOTS = False       # 保存前几张截图到 debug/ 文件夹
PK_DEBUG_SCREENSHOT_COUNT = 3          # 保存多少张截图用于调试

# 刷题模式下的题库策略（仅 RUN_MODE=practice 时生效）
# collect：仅新题采绿后写入；overwrite：每题采绿后覆盖题库
PRACTICE_TIKU_MODE = "overwrite"  # collect | overwrite

# 刷题连续轮数（每轮 QUESTION_COUNT 题）
PRACTICE_ROUNDS = 10

# 练习结束页点击「继续练习」：区域内相对坐标 (0~1)
CONTINUE_PRACTICE_REL_POS: Tuple[float, float] = (0.5, 0.5)
CONTINUE_PRACTICE_POS: Optional[Tuple[int, int]] = None

# 点击继续练习后等待首屏（秒）
POST_CONTINUE_SLEEP_S = 1.0

# ---------------------------------------------------------------------------
# 运行参数
# ---------------------------------------------------------------------------

# 循环答题数量
QUESTION_COUNT = 30

# 点击间隔随机范围（秒）— 快路径尽量无延迟
CLICK_DELAY_MIN = 1
CLICK_DELAY_MAX = 2

# 答题成功后等待小程序跳题（practice 模式，秒）
POST_ANSWER_SLEEP_S = 3

# 多选提交后等待跳题（practice，秒）
POST_ANSWER_MULTI_SLEEP_S = 3

# exam 答完后歇一会儿再截屏（秒）；题号确认通过后可适当调低
EXAM_POST_ANSWER_SLEEP_S = 0.8
EXAM_POST_ANSWER_MULTI_SLEEP_S = 0.85

# 答完后：画面差分 + 题号轮询
QUESTION_NUM_POLL_TIMEOUT_S = 3.0
QUESTION_NUM_POLL_INTERVAL_S = 0.08

# peek_question_number 用：OCR 截图顶部比例（保留供调试）
QUESTION_NUM_CROP_HEIGHT_RATIO = 0.35

# 首屏 / 重试同一题时的短暂等待（秒）
INITIAL_CAPTURE_SLEEP_S = 0.3
RETRY_SAME_QUESTION_SLEEP_S = 0.10

# pyautogui 安全设置（在 main.py 启动时应用）
PYAUTOGUI_FAILSAFE = True
PYAUTOGUI_PAUSE = 0

# ---------------------------------------------------------------------------
# 屏幕变化检测（轻量截屏对比）
# ---------------------------------------------------------------------------

# 缩小对比图宽度（像素），越小越省 CPU
SCREEN_DIFF_WIDTH = 200

# 轮询间隔（毫秒）
SCREEN_POLL_INTERVAL_MS = 50

# 判定「画面已变化」的差分阈值
SCREEN_CHANGE_THRESHOLD = 4.0

# 判定「画面已稳定」的差分阈值
SCREEN_STABLE_THRESHOLD = 1.5

# 连续多少帧稳定才算稳定
SCREEN_STABLE_FRAMES = 2

# 等待跳题（变化+稳定）的最长时间（秒）— 快路径主循环不再使用
SCREEN_WAIT_CHANGE_TIMEOUT_S = 0.5

# 仅等待稳定的最长时间（秒）
SCREEN_WAIT_STABLE_TIMEOUT_S = 0.5

# ---------------------------------------------------------------------------
# 绿色高亮轮询（替代固定 sleep）
# ---------------------------------------------------------------------------

# HSV 轮询间隔（毫秒）
GREEN_POLL_INTERVAL_MS = 30

# 单选：等待绿色高亮最长（毫秒），考试/快路径新题
GREEN_SINGLE_TIMEOUT_MS = 400

# 刷题 overwrite 采绿超时（毫秒），略长便于短选项
GREEN_PRACTICE_SINGLE_TIMEOUT_MS = 700
GREEN_PRACTICE_MULTI_TIMEOUT_MS = 700

# 多选：提交后等待绿色高亮最长（毫秒）
GREEN_MULTI_TIMEOUT_MS = 400

# 多选绿色检测连续稳定轮数（1=更快）
GREEN_MULTI_STABLE_ROUNDS = 1

# 单选：至少多少绿色像素才算高亮
GREEN_SINGLE_MIN_PIXELS = 30

# 单选：相对胜出回退（max >= ratio*second 且 max >= min 时也算命中）
GREEN_SINGLE_RELATIVE_RATIO = 2.0
GREEN_SINGLE_RELATIVE_MIN = 10

# ---------------------------------------------------------------------------
# 模糊匹配
# ---------------------------------------------------------------------------

# 题干模糊匹配最低相似度（0~1），提高可减少误命中
FUZZY_QUESTION_THRESHOLD = 0.92

# 选项模糊匹配最低相似度（0~1）
FUZZY_OPTION_THRESHOLD = 0.75

# 短答案（规范化后字数 <= SHORT_ANSWER_MAX_LEN）使用更低阈值
SHORT_ANSWER_MAX_LEN = 4
SHORT_ANSWER_FUZZY_THRESHOLD = 0.50

# 题干交叉验证：中等相似度 + 选项匹配 → 视为命中（题干反选）
FUZZY_QUESTION_CROSS_THRESHOLD = 0.50

# 选项排序匹配最低接受分数（选项反选兜底）
FUZZY_OPTION_RANK_FLOOR = 0.35

# ---------------------------------------------------------------------------
# HSV 绿色高亮识别
# ---------------------------------------------------------------------------

GREEN_HSV_LOWER = (35, 40, 40)
GREEN_HSV_UPPER = (85, 255, 255)

# 多选：相对阈值（占最大绿色像素数的比例）
GREEN_RELATIVE_THRESHOLD = 0.30

# 多选：绝对最小绿色像素数（过滤噪声）
GREEN_MIN_PIXELS = 50

# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

# paddle：中文识别通常更准；easyocr：回退备选
OCR_BACKEND = "paddle"  # paddle | easyocr

OCR_LANG = ["ch_sim", "en"]

# True：有 CUDA 时用 GPU；False：强制 CPU
OCR_USE_GPU = True

# 单选/多选期望最少选项数（不足则继续等待，不答题）
MIN_OPTIONS_SINGLE_MULTI = 4

# 对白块选项区域单独 OCR 时的放大倍数（利于短词识别）
OPTION_OCR_UPSCALE = 2

# practice 模式下：选项规范化字数低于此值视为过短，触发 re-OCR
OPTION_REFINE_TRIGGER_LEN = 3

# ---------------------------------------------------------------------------
# 按钮与底部功能区关键词
# ---------------------------------------------------------------------------

# 选项区下方需排除的功能按钮（完整列表）
FOOTER_KEYWORDS = [
    "提交", "确定", "交卷", "确认",
    "下一题", "下一道", "继续", "再想办法",
]

# 提交类按钮（用于 OCR 定位点击）
SUBMIT_KEYWORDS = ["提交", "确定", "交卷", "确认"]

# 下一题类按钮
NEXT_KEYWORDS = ["下一题", "下一道", "继续"]

# 按钮固定坐标回退（屏幕绝对坐标，None 则用相对区域坐标）
SUBMIT_BUTTON_POS: Optional[Tuple[int, int]] = None
NEXT_BUTTON_POS: Optional[Tuple[int, int]] = None

# 确认按钮在截屏区域内的相对位置（右下角橙钮，优先于 OCR）
SUBMIT_BUTTON_REL_POS: Tuple[float, float] = (0.87, 0.818)

# 存入题库的答案最短有效字数（过滤 OCR 碎片如「不」）
MIN_ANSWER_TEXT_LEN = 2

# 多选新题入库至少几条有效变绿答案
MIN_MULTI_ANSWERS_TO_SAVE = 2

# ---------------------------------------------------------------------------
# 题型标记
# ---------------------------------------------------------------------------

TYPE_MARKERS: Dict[str, Tuple[str, ...]] = {
    "single": ("【单选题】", "单选题"),
    "multi": ("【多选题】", "多选题"),
    "judge": ("【判断题】", "判断题"),
}

# ---------------------------------------------------------------------------
# 正则表达式
# ---------------------------------------------------------------------------

# 题号标题：第1题【单选题】、第 1 题 【多选题】 等
QUESTION_HEADER_RE = re.compile(r"第\s*\d+\s*题")

# 兼容带 A/B/C/D 前缀的旧格式题库答案匹配
OPTION_PATTERN = re.compile(r"^([A-D])[\.、．\s]\s*(.*)$", re.IGNORECASE)

# ---------------------------------------------------------------------------
# 题目 / 选项解析（Y 坐标分区）
# ---------------------------------------------------------------------------

# 题目标题块之后，最多再合并几行作为题干正文（防止把选项吞进题干）
MAX_QUESTION_BODY_BLOCKS = 3

# 题干行之间允许的最大垂直间距（相对行高倍数，比选项间距更严格）
QUESTION_BODY_GAP_RATIO = 1.2

# 同一选项白块内多行 OCR 的合并间距（相对行高倍数）
OPTION_MERGE_GAP_RATIO = 0.85

# 顶部 UI 噪声关键词（不应被当作题干/选项）
HEADER_UI_KEYWORDS = ["我司答人", "已答题"]

# 顶部计时器：05:36、05.36.40、05.45.:33 等
HEADER_UI_TIMER_RE = re.compile(r"\d{1,2}[:.]\d{2}(?:[:.]\d{2})?")

# 练习结束页关键词（识别到则退出主循环）
FINISH_SCREEN_KEYWORDS = ["练习完毕", "正确题数", "击败人数", "查看排行", "继续练习"]

# PK 结束/断线页关键词（识别到则退出 PK 主循环）
PK_FINISH_SCREEN_KEYWORDS = [
    "挑战成功",
    "继续挑战",
    "炫耀成绩",
    "连接已中断",
    "WIN",
]

# ---------------------------------------------------------------------------
# 白块选项检测（OpenCV）
# ---------------------------------------------------------------------------

# 白块最小宽度占区域比例（PK 模式选项较窄，需兼容 ~40%）
WHITE_BOX_MIN_WIDTH_RATIO = 0.38

# 白块高度范围（像素 / 占区域高度比例）
WHITE_BOX_MIN_HEIGHT = 35
WHITE_BOX_MAX_HEIGHT_RATIO = 0.25

# 选项区最早出现的 Y（排除顶部用户栏）
WHITE_BOX_MIN_Y_RATIO = 0.20

# 计时器小白框最大面积占比
WHITE_BOX_TIMER_AREA_RATIO = 0.045

# HSV 白色：高亮度、低饱和度
WHITE_HSV_V_MIN = 175
WHITE_HSV_S_MAX = 70

# 相邻选项白块垂直间距（像素）
WHITE_BOX_GAP_MIN = 4
WHITE_BOX_GAP_MAX = 70

# 有效选项数量范围
WHITE_BOX_MIN_COUNT = 2
WHITE_BOX_MAX_COUNT = 6

# 题干与第一块选项之间的 OCR 分界留白（像素）
QUESTION_OPTION_MARGIN_PX = 10

# 无题号标记时，题干区域为第一白块上方多大范围（占图片高度比例）
# 只取 boundary_y 往上 这个比例*图高 范围内的文字作为题干，其余视为 UI 噪声
QUESTION_RANGE_ABOVE_OPTIONS = 0.10

# 单选/多选若白块只检出 2 个则视为误检，回退 Y 坐标解析（判断题除外）
WHITE_BOX_REJECT_TWO_FOR_SINGLE_MULTI = True
