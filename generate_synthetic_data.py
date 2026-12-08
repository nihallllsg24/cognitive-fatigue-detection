"""
Generates a synthetic dataset simulating 200 users typing/blinking over time
with a gradually increasing fatigue level, so we have something to train on
(no public dataset exists that syncs keystrokes + webcam + fatigue labels).
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N_USERS = 200
SAMPLES_PER_USER = 150  # ~150 x 30-second windows per simulated user


def simulate_user(user_id):
    base_flight = np.random.uniform(80, 180)
    base_hold = np.random.uniform(60, 140)
    base_ear = np.random.uniform(0.28, 0.36)
    base_blink = np.random.uniform(10, 20)

    rows = []
    fatigue_level = 0.0
    for t in range(SAMPLES_PER_USER):
        fatigue_level = float(np.clip(fatigue_level + np.random.uniform(-0.01, 0.02), 0, 1))
        label = 0 if fatigue_level < 0.33 else (1 if fatigue_level < 0.66 else 2)

        flight = base_flight * (1 + fatigue_level * np.random.uniform(0.3, 0.9)) + np.random.normal(0, 10)
        hold = base_hold * (1 + fatigue_level * np.random.uniform(0.2, 0.6)) + np.random.normal(0, 8)
        std_flight = abs(np.random.normal(15 + fatigue_level * 25, 5))
        backspace_rate = np.clip(0.02 + fatigue_level * 0.15 + np.random.normal(0, 0.02), 0, 1)
        wpm = max(10, 60 - fatigue_level * 35 + np.random.normal(0, 5))

        ear = np.clip(base_ear - fatigue_level * 0.08 + np.random.normal(0, 0.02), 0.1, 0.45)
        mar = np.clip(0.3 + fatigue_level * 0.25 + np.random.normal(0, 0.05), 0.1, 1.0)
        perclos = np.clip(fatigue_level * 60 + np.random.normal(0, 5), 0, 100)
        blink_rate = base_blink * (1 - fatigue_level * 0.3) + np.random.normal(0, 2)
        head_pitch = fatigue_level * 0.05 + np.random.normal(0, 0.01)

        tab_switch = max(0, np.random.poisson(1 + fatigue_level * 3))

        rows.append({
            "user_id": user_id, "t": t,
            "avg_flight_time": flight, "std_flight_time": std_flight,
            "avg_hold_time": hold, "backspace_rate": backspace_rate,
            "typing_speed_wpm": wpm,
            "avg_ear": ear, "avg_mar": mar, "perclos": perclos,
            "blink_count": blink_rate, "head_pitch": head_pitch,
            "tab_switches_per_min": tab_switch,
            "label": label,
        })
    return rows


def main():
    all_rows = []
    for uid in range(N_USERS):
        all_rows.extend(simulate_user(uid))
    df = pd.DataFrame(all_rows)
    df.to_csv("synthetic_fatigue_dataset.csv", index=False)
    print(f"Saved {len(df)} rows to synthetic_fatigue_dataset.csv")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
