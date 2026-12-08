# Cognitive Fatigue Detector — Run Guide

You already have the requirements installed. Do these steps **in order**, from
inside this project folder, using the same Python/venv where you installed
opencv-python, mediapipe, tensorflow, scikit-learn, streamlit, pynput.

## 1. Generate the synthetic training dataset
No real dataset exists that syncs keystrokes + webcam + fatigue labels, so we
simulate 200 users typing/blinking over a work session (same approach as the
report).

```bash
python generate_synthetic_data.py
```
Creates `synthetic_fatigue_dataset.csv` (~30,000 rows).

## 2. Train the three models
Trains the Personalized SVM (keystroke stats), the Bidirectional LSTM
(keystroke sequences) and the MLP (facial geometry), and saves them to `./models/`.

```bash
python train_models.py
```
Takes a couple of minutes on CPU. You'll see test accuracy printed for each
of the three models.

## 3. Launch the dashboard
```bash
streamlit run dashboard.py
```
This opens `http://localhost:8501` in your browser. Grant camera permission
when prompted. Start typing normally — after ~30 seconds of activity you'll
see your first fatigue reading.

## 4. (Optional) Test each tracker standalone
Useful for debugging camera/keyboard capture issues before running the full dashboard:
```bash
python keyboard_tracker.py   # type for 30s, watch printed stats
python facial_tracker.py     # look at the webcam for 30s, watch printed stats
```

## How it fits together
```
keyboard_tracker.py  ─┐
facial_tracker.py    ─┼──> fusion_engine.py (SVM+LSTM+MLP + EMA baseline) ──> fatigue_data.db (SQLite)
window_tracker.py    ─┘                                                            │
                                                                                    ▼
                                                                       dashboard.py (Streamlit UI)
```

- **Privacy**: `keyboard_tracker.py` never stores the actual character typed —
  every printable key is collapsed to the token `"CHAR"` before it touches disk.
  `facial_tracker.py` discards each raw frame right after computing EAR/MAR;
  only the numeric ratios are kept.
- **Adaptive baseline**: `fusion_engine.py` keeps a per-user Exponential Moving
  Average (`alpha=0.05`) in the `baseline` table of `fatigue_data.db`, so the
  same raw score means something different for a naturally fast typer vs. a
  slow one. It persists across restarts (delete `fatigue_data.db` to reset).
- **Windows-only feature**: `window_tracker.py` (active-window/tab-switch
  tracking) needs `pywin32` and only works on Windows; it silently no-ops
  elsewhere so the rest of the app still runs on macOS/Linux.

## Notes / things you may want to tune
- `SEQ_LEN = 10` in `fusion_engine.py`/`train_models.py` means the LSTM needs
  10 consecutive 30-second windows (~5 minutes) before it starts contributing
  — until then, fusion runs on SVM + MLP only. That's expected, not a bug.
- Thresholds for ALERT / MILD_FATIGUE / SEVERE_FATIGUE (0.40 / 0.66) live in
  `fusion_engine.py` — tune to taste.
- If your webcam index isn't 0, pass `FacialTracker(camera_id=1)` in `dashboard.py`.
- The Streamlit auto-refresh at the end of `dashboard.py` uses a simple
  `time.sleep()` + `st.rerun()` loop. If you want smoother refresh without
  blocking, install `streamlit-autorefresh` and swap it in.
