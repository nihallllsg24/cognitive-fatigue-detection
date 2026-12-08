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

from uuid import uuid4
from browser_component import browser_tracker, browser_keyboard
from browser_engine import BrowserFatigueEngine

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
        f"Uncalibrated model indicator: {result.confidence:.0f}%.  \n\n"
        f"Window fatigue score: **{result.fatigue_score:.3f}**"
    )


def add_alert_log_entry(result, session_minutes):
    ts_str = datetime.now().strftime("%H:%M:%S")
    if result.label == "ALERT":
        msg = f"Model classified this window as alert (score: {result.fatigue_score*100:.0f}%). Session time: {session_minutes:.0f} min."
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
    st.session_state.engine = BrowserFatigueEngine()
    st.session_state.user_id = uuid4().hex
    st.session_state.last_face_stamp = None
    st.session_state.last_key_stamp = None
    st.session_state.face_seen = 0.0
    st.session_state.key_seen = 0.0
    st.session_state.previous_face = None
    st.session_state.previous_keys = None
    st.session_state.previous_sources = (False, False)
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
    st.caption("Private session: " + st.session_state.user_id[:8])
    refresh_seconds = st.slider("Refresh interval (sec)", 2, 15, 5)

    if st.button("☕ I took a break"):
        st.session_state.breaks_taken += 1
        st.session_state.last_break = time.time()
        st.session_state.engine._seq_buffer.pop(st.session_state.user_id, None)
        st.success("Break recorded. Keyboard sequence reset.")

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
    face = browser_tracker(key="camera")

    st.divider()
    st.markdown(
        """<div class="privacy-box">🔒 <b>No key characters are stored.</b><br>
        Only timing metadata and facial geometry ratios are processed.
        Camera frames and typed text remain in your browser. Aggregate features are sent to the server. Prediction history is kept in session memory.</div>""",
        unsafe_allow_html=True,
    )
    st.caption("Cognitive Fatigue Monitor v1.1 | Browser-assisted inference")

# ---------------- browser keyboard ----------------

st.title("Cognitive Fatigue Monitor")

st.warning(
    "Experimental fatigue estimation using models trained on "
    "synthetic data. Not a medical or safety assessment."
)

with st.expander("Keyboard Tracking Exercise", expanded=True):
    keys = browser_keyboard(key="keyboard")

ss = st.session_state
now = time.monotonic()

if face != ss.previous_face:
    ss.previous_face = face
    ss.face_seen = now

if keys != ss.previous_keys:
    ss.previous_keys = keys
    ss.key_seen = now

fa = face if (
    face
    and face.get("face_detected")
    and face.get("samples", 0) >= 10
    and now - ss.face_seen <= 5
) else None

ks = keys if (
    keys
    and keys.get("active")
    and keys.get("n_events", 0) >= 3
    and now - ss.key_seen <= 35
) else None

face_stamp = fa.get("timestamp") if fa else None
key_stamp = ks.get("timestamp") if ks else None

new_face = bool(fa and face_stamp != ss.last_face_stamp)
new_keys = bool(ks and key_stamp != ss.last_key_stamp)

sources = (bool(fa), bool(ks))

if sources != ss.previous_sources:
    ss.last_result = None
    ss.last_deviations = {}
    ss.previous_sources = sources

if not ks:
    ss.engine._seq_buffer.pop(ss.user_id, None)

if not fa and not ks:
    ss.last_result = None
    ss.last_deviations = {}

elif new_keys or (
    new_face and not ks
    and now - ss.last_tick >= refresh_seconds
):
    result = ss.engine.predict(
        keystroke_features=ks if new_keys else None,
        facial_features=fa,
        tab_features=None,
        user_id=ss.user_id
    )

    ss.last_result = result
    ss.last_tick = now
    ss.last_face_stamp = face_stamp

    if new_keys:
        ss.last_key_stamp = key_stamp

    ss.label_counts[result.label] += 1

    combined_feats = {}

    if new_keys:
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

    ss.last_deviations = ss.baseline.update_and_deviate(
        combined_feats
    )

    add_alert_log_entry(result, session_min)

result = ss.last_result
deviations = ss.last_deviations

sequence_length = len(
    ss.engine._seq_buffer.get(ss.user_id, [])
)

a, b, c = st.columns(3)

a.metric("MLP", "Active" if fa else "Waiting")
b.metric("SVM", "Active" if ks else "Waiting")
c.metric(
    "Bi-LSTM",
    "Ready" if sequence_length >= 10
    else f"{sequence_length}/10 windows"
)

if result is None:
    st.info("Waiting for a valid sensor prediction.")

# ---------------- header ----------------

st.caption("Real-time adaptive fatigue detection via keystroke dynamics & facial analytics.")

if result:
    banner = {
        "ALERT": ("🟢 Model classification: Alert", "success"),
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
        names = {
            "keystroke_fatigue_prob": "SVM",
            "facial_fatigue_prob": "MLP",
            "sequence_fatigue_prob": "Bi-LSTM"
        }

        contributions = {
            label: result.explain[key] * 100
            for key, label in names.items()
            if key in result.explain
        }

        if contributions:
            st.bar_chart(
                pd.DataFrame.from_dict(
                    contributions,
                    orient="index",
                    columns=["Severe-class probability (%)"]
                )
            )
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

    st.subheader("Keyboard Analytics")

    if ks:
        a, b = st.columns(2)

        a.metric(
            "Typing Speed",
            f'{ks["typing_speed_wpm"]:.1f} WPM'
        )

        b.metric(
            "Hold Time",
            f'{ks["avg_hold_time"]:.1f} ms'
        )

        a.metric(
            "Flight Time",
            f'{ks["avg_flight_time"]:.1f} ms'
        )

        b.metric(
            "Backspace Rate",
            f'{ks["backspace_rate"]*100:.1f}%'
        )
    else:
        st.info("Complete a 30-second typing window.")

    st.caption(
        "OS-wide window switching is unavailable "
        "in this browser implementation."
    )

    st.subheader(" Facial Analytics — Live")
    fa_now = fa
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
    f"Cognitive Fatigue Monitor | Browser feature extraction | Session-local history | "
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



# Periodic sensor expiry check
@st.fragment(run_every=2)
def check_sensor_timeout():
    ss = st.session_state
    now = time.monotonic()

    face_expired = (
        ss.previous_sources[0]
        and now - ss.face_seen > 5
    )

    key_expired = (
        ss.previous_sources[1]
        and now - ss.key_seen > 35
    )

    if face_expired or key_expired:
        st.rerun()

check_sensor_timeout()
