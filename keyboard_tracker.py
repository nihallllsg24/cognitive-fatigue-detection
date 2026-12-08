"""
KeyboardTracker
---------------
Captures keystroke TIMING ONLY (never the actual character) using pynput,
computes flight time (gap between keys) and hold time (how long a key
is held), and exposes a rolling 30-second feature window.
"""

import time
import threading
from collections import deque

import numpy as np
try:
    from pynput import keyboard
except ImportError:
    keyboard = None

MIN_HOLD_TIME_MS = 10
MAX_HOLD_TIME_MS = 2000


class KeyboardTracker:
    def __init__(self, window_seconds: int = 30):
        self.window_seconds = window_seconds
        self._pending = {}
        self._buffer = deque()   # (timestamp, hold_ms, flight_ms)
        self._lock = threading.Lock()
        self._listener = None

        self._last_release_t = None
        self.total_keystrokes = 0
        self._error_count = 0
        self._total_chars = 0

    # ---------- lifecycle ----------
    def start(self):
        if keyboard is None:
            return
        self._listener = keyboard.Listener(
            on_press=self._on_press, on_release=self._on_release
        )
        self._listener.start()

    def stop(self):
        if self._listener:
            self._listener.stop()

    # ---------- privacy tokenizer ----------
    @staticmethod
    def _get_key_id(key):
        # Never store the real character -> collapse all printable keys to "CHAR"
        try:
            _ = key.char
            return "CHAR"
        except AttributeError:
            return str(key)  # e.g. Key.backspace, Key.space, Key.enter

    # ---------- hooks ----------
    def _on_press(self, key):
        key_id = self._get_key_id(key)
        with self._lock:
            if key_id in self._pending:
                return  # OS auto-repeat guard
            self._pending[key_id] = time.perf_counter()

    def _on_release(self, key):
        key_id = self._get_key_id(key)
        now = time.perf_counter()
        with self._lock:
            if key_id not in self._pending:
                return
            press_t = self._pending.pop(key_id)
            hold_ms = (now - press_t) * 1000.0

            flight_ms = None
            if self._last_release_t is not None:
                flight_ms = (press_t - self._last_release_t) * 1000.0
            self._last_release_t = now

            if MIN_HOLD_TIME_MS <= hold_ms <= MAX_HOLD_TIME_MS:
                self._buffer.append((now, hold_ms, flight_ms))
                self.total_keystrokes += 1
                if key_id == "Key.backspace":
                    self._error_count += 1
                else:
                    self._total_chars += 1
            self._trim(now)

    def _trim(self, now):
        while self._buffer and (now - self._buffer[0][0]) > self.window_seconds:
            self._buffer.popleft()

    # ---------- public API ----------
    def get_window(self):
        """Returns a dict of aggregated stats for the last `window_seconds`,
        or None if not enough data has been captured yet."""
        with self._lock:
            data = list(self._buffer)

        if len(data) < 3:
            return None

        holds = np.array([d[1] for d in data])
        flights = np.array([d[2] for d in data if d[2] is not None])
        n_total = max(self.total_keystrokes, 1)
        wpm = (self._total_chars / 5.0) / (self.window_seconds / 60.0)

        return {
            "avg_flight_time": float(np.mean(flights)) if len(flights) else 0.0,
            "std_flight_time": float(np.std(flights)) if len(flights) else 0.0,
            "avg_hold_time": float(np.mean(holds)),
            "std_hold_time": float(np.std(holds)),
            "backspace_rate": self._error_count / n_total,
            "typing_speed_wpm": wpm,
            "n_events": len(data),
        }


if __name__ == "__main__":
    # quick manual test: run this file, type for 30+ seconds, watch the output
    kt = KeyboardTracker()
    kt.start()
    print("Type something for 30+ seconds... (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(5)
            print(kt.get_window())
    except KeyboardInterrupt:
        kt.stop()
