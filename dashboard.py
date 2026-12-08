"""
Streamlit dashboard matching the report's mockup layout:
sidebar session summary + live camera + privacy notice, main area with
signal contributions, baseline deviation bars, tab-switch timeline,
live facial analytics cards, explainability panel, and an alert log.

Run with:  streamlit run dashboard.py
"""

import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from keyboard_tracker import KeyboardTracker
from facial_tracker import FacialTracker
from window_tracker import WindowTracker
from fusion_engine import AdaptiveFatigueEngine

st.set_page_config(page_title="Cognitive Fatigue Monitor", layout="wide")

CLASS_NAMES = ["Alert", "Mild Fatigue", "Severe Fatigue"]

CARD_CSS = """
<style>
.metric-card {
    background-color: #1e1e26; border-radius: 10px; padding: 14px 10px;
    text-align: center; border: 1px solid #333;
}
.metric-card .label { font-size: 12px; color: #9aa0a6; text-transform: uppercase; }
.metric-card .value { font-size: 26px; font-weight: 700; margin-top: 4px; }
.metric-card .sub { font-size: 11px; color: #7a7f85; margin-top: 2px; }
.bar-row { margin-bottom: 8px; }
.bar-label { font-size: 12px; color: #cfd3d6; display: flex; justify-content: space-between; }
.bar-track { background-color: #2a2a33; border-radius: 4px; height: 8px; width: 100%; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 4px; }
.privacy-box {
    background-color: #16233a; border: 1px solid #2d4a75; border-radius: 8px;
    padding: 12px; font-size: 13px; color: #b9c7e0;
}
.alert-item { border-left: 3px solid; padding: 6px 10px; margin-bottom: 8px; font-size: 13px; }
.alert-mild { border-color: #e0a800; }
.alert-severe { border-color: #d9363e; }
.alert-ok { border-color: #2e9e4f; }
</style>
"""
st.markdown(CARD_CSS, unsafe_allow_html=True)


class FeatureBaseline:
    """Tracks a slow EMA per numeric feature so we can show '% deviation
    from your personal baseline' the same way the fusion engine does for
    the overall fatigue score, just per-signal and for display only."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.means = {}

    def update_and_deviate(self, feats: dict) -> dict:
        deviations = {}
        for k, v in feats.items():
            if not isinstance(v, (int, float)):
                continue
            prev = self.means.get(k)
            if prev is None or abs(prev) < 1e-9:
                deviations[k] = 0.0
            else:
                deviations[k] = (v - prev) / abs(prev) * 100.0
            self.means[k] = v if prev is None else self.alpha * v + (1 - self.alpha) * prev
        return deviations


def metric_card(label, value, sub, color="#e6e6e6"):
    st.markdown(
        f"""<div class="metric-card">
                <div class="label">{label}</div>
                <div class="value" style="color:{color}">{value}</div>
                <div class="sub">{sub}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def deviation_bar(label, pct):
    pct = 0.0 if pct is None else pct
    width = min(abs(pct), 100)
    color = "#d9363e" if pct >= 0 else "#2e9e4f"
    sign = "+" if pct >= 0 else ""
    st.markdown(
        f"""<div class="bar-row">
                <div class="bar-label"><span>{label}</span><span>{sign}{pct:.0f}%</span></div>
                <div class="bar-track"><div class="bar-fill" style="width:{width}%;background:{color}"></div></div>
            </div>""",
        unsafe_allow_html=True,
    )


def build_explanation(result, deviations):
    if not result:
        return "Collecting data..."
    parts = []
    ts = deviations.get("Typing Speed")
    ht = deviations.get("Key Hold Time")
    if ts is not None and ts < -15:
        parts.append(f"typing speed dropped {abs(ts):.0f}% below your baseline")
    if ht is not None and ht > 15:
        parts.append(f"key hold time is {ht:.0f}% longer than usual (sluggish keypresses)")
    ear_dev = deviations.get("Blink Rate")
    if ear_dev is not None and ear_dev < -10:
        parts.append("reduced blink rate / eye fatigue indicators observed")

    if not parts:
        parts.append("signals are close to your normal baseline")

    body = " and ".join(parts)
    verdict = {
        "ALERT": "consistent with a normal, alert state",
        "MILD_FATIGUE": "consistent with mild cognitive fatigue",
        "SEVERE_FATIGUE": "consistent with significant cognitive fatigue",
    }[result.label]

    return (
        f"{body.capitalize()} — {verdict}. "
        f"Confidence: {result.confidence:.0f}%.  \n\n"
        f"Window fatigue score: **{result.fatigue_score:.3f}**"
    )


def add_alert_log_entry(result, session_minutes):
    ts_str = datetime.now().strftime("%H:%M:%S")
    if result.label == "ALERT":
        msg = f"You're performing well (score: {result.fatigue_score*100:.0f}%). Session time: {session_minutes:.0f} min."
        css_class, icon = "alert-ok", "✅ Alert"
    else:
        pretty = "Mild Fatigue" if result.label == "MILD_FATIGUE" else "Severe Fatigue"
        msg = (f"{pretty} detected (score: {result.fatigue_score*100:.0f}%). "
               f"Consider a 5-min break, adjust lighting, or do a quick stretch.")
        css_class = "alert-mild" if result.label == "MILD_FATIGUE" else "alert-severe"
        icon = f"⚠ {pretty}"

    st.session_state.alert_log.insert(0, {"time": ts_str, "icon": icon, "msg": msg, "css": css_class})
    st.session_state.alert_log = st.session_state.alert_log[:20]


# ---------------- one-time setup ----------------
if "engine" not in st.session_state:
    st.session_state.engine = AdaptiveFatigueEngine()
    st.session_state.ks_monitor = KeyboardTracker()
    st.session_state.facial_monitor = FacialTracker()
    st.session_state.tab_monitor = WindowTracker()

    st.session_state.ks_monitor.start()
    st.session_state.facial_monitor.start()
    st.session_state.tab_monitor.start()

    st.session_state.user_id = "user_001"
    st.session_state.last_tick = 0.0
    st.session_state.last_result = None
    st.session_state.breaks_taken = 0
    st.session_state.session_start = time.time()
    st.session_state.last_break = time.time()
    st.session_state.baseline = FeatureBaseline(alpha=0.1)
    st.session_state.last_deviations = {}
    st.session_state.alert_log = []
    st.session_state.label_counts = {"ALERT": 0, "MILD_FATIGUE": 0, "SEVERE_FATIGUE": 0}

# ---------------- sidebar controls ----------------
with st.sidebar:
    st.header("Controls")
    user_id = st.text_input("User ID", value=st.session_state.user_id)
    st.session_state.user_id = user_id
    refresh_seconds = st.slider("Refresh interval (sec)", 2, 15, 5)

    if st.button("☕ I took a break"):
        st.session_state.breaks_taken += 1
        st.session_state.last_break = time.time()
        st.session_state.engine._save_baseline(st.session_state.user_id, 0.2)
        st.success("Baseline reset — nice work.")

    st.divider()
    st.subheader("Session Summary")
    session_min = (time.time() - st.session_state.session_start) / 60.0
    since_break_min = (time.time() - st.session_state.last_break) / 60.0
    r = st.session_state.last_result
    st.metric("Latest Score", f"{(r.fatigue_score*100):.0f}%" if r else "—")
    st.metric("Session", f"{session_min:.0f} min")
    st.metric("Since Break", f"{since_break_min:.0f} min")

    st.divider()
    st.subheader("Live Camera Feed")
    frame = st.session_state.facial_monitor.get_frame()
    if frame is not None:
        st.image(frame, channels="RGB", width=260, caption="Live face capture")
    else:
        st.caption("Waiting for camera...")

    st.divider()
    st.markdown(
        """<div class="privacy-box">🔒 <b>No key characters are stored.</b><br>
        Only timing metadata and facial geometry ratios are processed.
        All data stays on-device.</div>""",
        unsafe_allow_html=True,
    )
    st.caption("Cognitive Fatigue Monitor v1.1 | On-device inference")

# ---------------- tick the fusion engine ----------------
now = time.time()
if now - st.session_state.last_tick > refresh_seconds:
    ks = st.session_state.ks_monitor.get_window()
    fa = st.session_state.facial_monitor.get_window()
    tb = st.session_state.tab_monitor.get_window()

    if not ks and not (fa and fa.get("face_detected")):
        st.info("Waiting for valid sensor data. No fatigue prediction available.")
        time.sleep(2)
        st.rerun()

    result = st.session_state.engine.predict(
        keystroke_features=ks, facial_features=fa, tab_features=tb,
        user_id=st.session_state.user_id,
    )
    st.session_state.last_result = result
    st.session_state.last_tick = now
    st.session_state.label_counts[result.label] += 1

    combined_feats = {}
    if ks:
        combined_feats.update({
            "Flight Time": ks["avg_flight_time"],
            "Key Hold Time": ks["avg_hold_time"],
            "Typing Speed": ks["typing_speed_wpm"],
            "N Events": ks["n_events"],
            "Speed Variability": ks["std_flight_time"],
            "Error Rate": ks["backspace_rate"] * 100,
        })
    if fa:
        combined_feats.update({
            "Blink Rate": fa["blink_count"],
            "PERCLOS": fa["perclos"],
        })
    st.session_state.last_deviations = st.session_state.baseline.update_and_deviate(combined_feats)
    add_alert_log_entry(result, session_min)

result = st.session_state.last_result
deviations = st.session_state.last_deviations

# ---------------- header ----------------
st.title(" Cognitive Fatigue Monitor")
st.caption("Real-time adaptive fatigue detection via keystroke dynamics & facial analytics.")

if result:
    banner = {
        "ALERT": ("🟢 You're alert", "success"),
        "MILD_FATIGUE": ("🟡 Mild fatigue detected — consider a short break", "warning"),
        "SEVERE_FATIGUE": ("🔴 Significant fatigue detected — take a break", "error"),
    }[result.label]
    text, kind = banner
    getattr(st, kind)(text)

main_left, main_right = st.columns([2, 1])

# ==================== LEFT COLUMN ====================
with main_left:
    st.subheader("📊 Signal Contributions")
    if result and result.explain:
        svm_p = result.explain.get("svm_probs", [0, 0, 0])
        lstm_p = result.explain.get("lstm_probs", [0, 0, 0])
        mlp_p = result.explain.get("mlp_probs", [0, 0, 0])
        fused_p = result.explain.get("fused_probs", [0, 0, 0])

        fig, ax = plt.subplots(figsize=(6, 3))
        x = np.arange(len(CLASS_NAMES))
        width = 0.2
        ax.bar(x - 1.5*width, np.array(svm_p)*100, width, label="Keystroke", color="#4c72b0")
        ax.bar(x - 0.5*width, np.array(mlp_p)*100, width, label="Facial", color="#c44e52")
        ax.bar(x + 0.5*width, np.array(fused_p)*100, width, label="Fused", color="#dd8452")
        ax.bar(x + 1.5*width, np.array(lstm_p)*100, width, label="Sequence", color="#55a868")
        ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES)
        ax.set_ylabel("Probability (%)"); ax.set_ylim(0, 100)
        ax.legend(fontsize=8, loc="upper right")
        fig.patch.set_alpha(0); ax.set_facecolor("none")
        ax.tick_params(colors="#cfd3d6"); ax.xaxis.label.set_color("#cfd3d6")
        ax.yaxis.label.set_color("#cfd3d6")
        for spine in ax.spines.values():
            spine.set_color("#555")
        st.pyplot(fig, clear_figure=True)
    else:
        st.write("Waiting for first prediction...")

    st.subheader("📐 Deviation From Your Baseline")
    if deviations:
        for label in ["Flight Time", "Key Hold Time", "Typing Speed", "N Events",
                       "Speed Variability", "Error Rate", "Blink Rate", "PERCLOS"]:
            if label in deviations:
                deviation_bar(label, deviations[label])
    else:
        st.write("Baseline not established yet — keep working normally.")

    st.subheader("🪟 Tab Switch Timeline (Last 10 min)")
    labels, counts = st.session_state.tab_monitor.get_timeline(bin_minutes=1, total_minutes=10)
    tl_df = pd.DataFrame({"Minutes ago": labels, "Switches": counts}).set_index("Minutes ago")
    st.bar_chart(tl_df)
    if not st.session_state.tab_monitor.get_window()["available"]:
        st.caption("⚠ Tab-switch tracking needs pywin32 and only works on Windows.")

    st.subheader(" Facial Analytics — Live")
    fa_now = st.session_state.facial_monitor.get_window()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        val = f"{fa_now['avg_ear']:.3f}" if fa_now else "—"
        metric_card("Eye Aspect Ratio", val, "< 0.20 = closed",
                     "#2e9e4f" if fa_now and fa_now["avg_ear"] >= 0.2 else "#d9363e")
    with c2:
        val = f"{fa_now['avg_mar']:.3f}" if fa_now else "—"
        metric_card("Mouth Aspect Ratio", val, "> 0.55 = yawn",
                     "#d9363e" if fa_now and fa_now["avg_mar"] > 0.55 else "#2e9e4f")
    with c3:
        val = f"{fa_now['perclos']:.0f}%" if fa_now else "—"
        metric_card("PERCLOS (est.)", val, "% time eyes closed",
                     "#d9363e" if fa_now and fa_now["perclos"] > 40 else "#2e9e4f")
    with c4:
        detected = fa_now["face_detected"] if fa_now else False
        metric_card("Face Status", "Detected ✓" if detected else "Not Found",
                     "MediaPipe FaceMesh", "#2e9e4f" if detected else "#d9363e")

# ==================== RIGHT COLUMN ====================
with main_right:
    st.subheader("💡 Explainability")
    if result:
        box_color = {"ALERT": "#123a1e", "MILD_FATIGUE": "#3a3212", "SEVERE_FATIGUE": "#3a1414"}[result.label]
        st.markdown(
            f"""<div style="background:{box_color};border-radius:8px;padding:12px;font-size:13px;">
            {build_explanation(result, deviations)}
            </div>""",
            unsafe_allow_html=True,
        )
    else:
        st.write("No prediction yet.")

    st.subheader("🔔 Alert Log")
    log_box = st.container()
    with log_box:
        for entry in st.session_state.alert_log:
            st.markdown(
                f"""<div class="alert-item {entry['css']}">
                    <b>{entry['icon']}</b> &nbsp;<span style="color:#888">{entry['time']}</span><br>
                    {entry['msg']}
                </div>""",
                unsafe_allow_html=True,
            )
        if not st.session_state.alert_log:
            st.write("No alerts yet.")

# ---------------- footer status bar ----------------
st.divider()
total = sum(st.session_state.label_counts.values()) or 1
alert_pct = st.session_state.label_counts["ALERT"] / total * 100
mild_pct = st.session_state.label_counts["MILD_FATIGUE"] / total * 100
severe_pct = st.session_state.label_counts["SEVERE_FATIGUE"] / total * 100
st.caption(
    f"Cognitive Fatigue Monitor | All processing on-device | No data stored or transmitted | "
    f"Session: {session_min:.0f} min | Alert {alert_pct:.0f}% | Mild {mild_pct:.0f}% | Severe {severe_pct:.0f}%"
)

# ---------------- trend chart ----------------
st.subheader("📈 Fatigue Trend")
history = st.session_state.engine.get_history(st.session_state.user_id, limit=200)
if history:
    df = pd.DataFrame(history, columns=["timestamp", "raw_score", "ema_baseline", "label"])
    df["time"] = pd.to_datetime(df["timestamp"], unit="s")
    st.line_chart(df.set_index("time")[["raw_score", "ema_baseline"]])
else:
    st.write("No history yet — wait for the first tick.")

# ---------------- auto-refresh loop ----------------
time.sleep(1)
if hasattr(st, "rerun"):
    st.rerun()
else:
    st.experimental_rerun()
