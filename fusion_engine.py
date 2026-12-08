"""
AdaptiveFatigueEngine
----------------------
Loads the three trained models, runs late fusion, and maintains a
per-user Exponential Moving Average (EMA) baseline (alpha=0.05) so the
same raw score means different things for different people.
"""

import time
import pickle
import sqlite3
from dataclasses import dataclass, field
from typing import Optional, Dict

import numpy as np
from tensorflow import keras

DB_PATH = "fatigue_data.db"
ALPHA = 0.05
KEY_FEATS = ["avg_flight_time", "std_flight_time", "avg_hold_time", "backspace_rate", "typing_speed_wpm"]
FACE_FEATS = ["avg_ear", "avg_mar", "perclos", "blink_count", "head_pitch"]
SEQ_LEN = 10


@dataclass
class FatigueResult:
    fatigue_score: float          # smoothed EMA baseline, 0..1
    label: str                    # ALERT / MILD_FATIGUE / SEVERE_FATIGUE
    confidence: float             # 0..100
    explain: Dict = field(default_factory=dict)


class AdaptiveFatigueEngine:
    def __init__(self, models_dir: str = "models"):
        with open(f"{models_dir}/svm_model.pkl", "rb") as f:
            d = pickle.load(f)
            self.svm, self.svm_scaler = d["model"], d["scaler"]

        self.mlp = keras.models.load_model(f"{models_dir}/mlp_model.h5")
        with open(f"{models_dir}/mlp_scaler.pkl", "rb") as f:
            self.mlp_scaler = pickle.load(f)

        self.lstm = keras.models.load_model(f"{models_dir}/lstm_model.h5")
        with open(f"{models_dir}/lstm_scaler.pkl", "rb") as f:
            self.lstm_scaler = pickle.load(f)

        self._seq_buffer = {}   # user_id -> list of feature vectors (last SEQ_LEN windows)
        self._ema_cache = {}    # user_id -> cached EMA value
        self._init_db()

    # ---------------- persistence ----------------
    def _init_db(self):
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""CREATE TABLE IF NOT EXISTS fatigue_log (
            timestamp REAL, user_id TEXT, raw_score REAL,
            ema_baseline REAL, status_label TEXT)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS baseline (
            user_id TEXT PRIMARY KEY, ema REAL)""")
        conn.commit()
        conn.close()

    def _load_baseline(self, user_id):
        if user_id in self._ema_cache:
            return self._ema_cache[user_id]
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute("SELECT ema FROM baseline WHERE user_id=?", (user_id,)).fetchone()
        conn.close()
        val = row[0] if row else 0.3  # start assuming alert
        self._ema_cache[user_id] = val
        return val

    def _save_baseline(self, user_id, val):
        self._ema_cache[user_id] = val
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO baseline(user_id, ema) VALUES (?,?) "
            "ON CONFLICT(user_id) DO UPDATE SET ema=excluded.ema",
            (user_id, val),
        )
        conn.commit()
        conn.close()

    def _log(self, user_id, raw, ema, label):
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO fatigue_log VALUES (?,?,?,?,?)",
            (time.time(), user_id, raw, ema, label),
        )
        conn.commit()
        conn.close()

    def get_history(self, user_id="default", limit=200):
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute(
            "SELECT timestamp, raw_score, ema_baseline, status_label FROM fatigue_log "
            "WHERE user_id=? ORDER BY timestamp DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
        conn.close()
        return rows[::-1]

    # ---------------- inference ----------------
    def predict(
        self,
        keystroke_features: Optional[dict],
        facial_features: Optional[dict],
        tab_features: Optional[dict],
        user_id: str = "default",
    ) -> FatigueResult:

        explain = {}
        probs, weights = [], []

        # --- Personalized SVM on keystroke stats ---
        if keystroke_features:
            x = np.array([[keystroke_features.get(f, 0.0) for f in KEY_FEATS]])
            x_s = self.svm_scaler.transform(x)
            p_key = self.svm.predict_proba(x_s)[0]
            probs.append(p_key); weights.append(0.35)
            explain["keystroke_fatigue_prob"] = round(float(p_key[-1]), 3)

        # --- Bidirectional LSTM on keystroke sequence ---
        if keystroke_features:
            buf = self._seq_buffer.setdefault(user_id, [])
            buf.append([keystroke_features.get(f, 0.0) for f in KEY_FEATS])
            if len(buf) > SEQ_LEN:
                buf.pop(0)
            if len(buf) == SEQ_LEN:
                seq = np.array(buf).reshape(1, SEQ_LEN, len(KEY_FEATS))
                seq_s = self.lstm_scaler.transform(
                    seq.reshape(-1, len(KEY_FEATS))
                ).reshape(seq.shape)
                p_seq = self.lstm.predict(seq_s, verbose=0)[0]
                probs.append(p_seq); weights.append(0.35)
                explain["sequence_fatigue_prob"] = round(float(p_seq[-1]), 3)

        # --- MLP on facial geometry ---
        if facial_features and facial_features.get("face_detected", True):
            xf = np.array([[facial_features.get(f, 0.0) for f in FACE_FEATS]])
            xf_s = self.mlp_scaler.transform(xf)
            p_face = self.mlp.predict(xf_s, verbose=0)[0]
            probs.append(p_face); weights.append(0.30)
            explain["facial_fatigue_prob"] = round(float(p_face[-1]), 3)

        if not probs:
            raw_score = 0.0
        else:
            weights = np.array(weights) / np.sum(weights)
            combined = np.zeros(3)
            for p, w in zip(probs, weights):
                combined += w * np.array(p)
            # weight "severe" more heavily than "mild" when collapsing to one score
            raw_score = float(np.clip(combined[1] * 0.5 + combined[2] * 1.0, 0, 1))

        # distraction guard: lots of tab switching shouldn't be read as pure fatigue
        if tab_features:
            tsw = tab_features.get("tab_switches_per_min", 0)
            if tsw > 8:
                raw_score *= 0.85
            explain["tab_switches_per_min"] = round(float(tsw), 2)

        baseline = self._load_baseline(user_id)
        new_baseline = ALPHA * raw_score + (1 - ALPHA) * baseline
        self._save_baseline(user_id, new_baseline)

        if new_baseline > 0.66:
            label = "SEVERE_FATIGUE"
        elif new_baseline > 0.40:
            label = "MILD_FATIGUE"
        else:
            label = "ALERT"

        confidence = float(new_baseline if label != "ALERT" else 1 - new_baseline) * 100

        self._log(user_id, raw_score, new_baseline, label)

        return FatigueResult(
            fatigue_score=new_baseline, label=label, confidence=confidence, explain=explain
        )
