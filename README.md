# paddleocr-quiz-autopilot

Screen-region OCR quiz autopilot for Windows, powered by **PaddleOCR** (GPU) and **PyAutoGUI**.

Capture a calibrated screen area, read questions and options, match against a local JSON question bank (fuzzy matching + option cross-validation), then auto-click answers.

## Features

- **practice** — Build or refresh the question bank from green correct-answer feedback
- **exam** — One-round auto-answer from the bank (no writes)
- **competition** — Print answers in the terminal only (manual clicking)
- **pk** — Real-time PvP auto-answer with scroll support for long questions

## Requirements

- Windows 10/11
- Python 3.10+ recommended
- NVIDIA GPU + CUDA (for `paddlepaddle-gpu`; CPU fallback may be slower)
- Quiz app window visible on screen

## Setup

```powershell
git clone https://github.com/ZBHzaiye/paddleocr-quiz-autopilot.git
cd paddleocr-quiz-autopilot
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Screen calibration (required)

**You must calibrate the capture region on your own machine.**  
Coordinates depend on monitor resolution, window position, and DPI. A shared `region.json` from another PC will not work.

1. Open the quiz window and keep it in a fixed position.
2. Set `RUN_MODE` in `config.py` (e.g. `practice`, `exam`, `pk`).
3. Run `python main.py`.
4. On first run (or when prompted), drag to select the quiz content area.
5. Calibration is saved to `region.json` locally (gitignored — not uploaded to GitHub).

Re-calibrate if you move or resize the window.

## Question bank

- `tiku.json` is created automatically on first run (gitignored).
- Use **practice** mode to collect answers from green feedback.
- **pk** / **exam** modes read from the bank only; they do not collect new questions.

## Configuration

Edit `config.py` for:

- `RUN_MODE` — `practice` | `exam` | `competition` | `pk`
- `PRACTICE_TIKU_MODE` — `collect` | `overwrite` (practice only)
- Timing, OCR thresholds, PK scroll/click delays, practice rounds, etc.

## Usage

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

Press **Ctrl+C** to stop safely (question bank is saved on exit in practice mode).

## Project layout

| File | Purpose |
|------|---------|
| `main.py` | Main loop and mode orchestration |
| `config.py` | All tunable constants |
| `ocr_engine.py` | OCR, parsing, fuzzy matching |
| `tiku.py` | Question bank load/save/query |
| `calibrator.py` | Screen region calibration |
| `color_detector.py` | Green answer detection (practice) |
| `option_detector.py` | White-box option detection |
| `screen_watcher.py` | Lightweight screen change detection |

## Disclaimer

For personal learning and automation experiments only. Use responsibly and in accordance with your organization's rules and applicable laws.
