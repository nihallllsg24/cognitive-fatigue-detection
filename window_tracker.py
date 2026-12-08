"""
WindowTracker
-------------
Counts how often the active OS window changes (distraction / context-switch
proxy). Uses pywin32 on Windows; degrades gracefully (returns 0) elsewhere.
Keeps both a short window (for the live rate) and a longer 10-minute
history (for the timeline chart on the dashboard).
"""

import time
import threading
from collections import deque

try:
    import win32gui
    HAS_WIN32 = True
except ImportError:
    HAS_WIN32 = False


class WindowTracker:
    def __init__(self, window_seconds: int = 30, history_seconds: int = 600):
        self.window_seconds = window_seconds
        self.history_seconds = history_seconds
        self._switches = deque()        # short buffer, for rate/min
        self._long_switches = deque()   # long buffer, for the timeline chart
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._last_title = None

    def start(self):
        if not HAS_WIN32:
            return  # silently disabled on non-Windows systems
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _get_active_title(self):
        try:
            hwnd = win32gui.GetForegroundWindow()
            return win32gui.GetWindowText(hwnd)
        except Exception:
            return None

    def _run(self):
        while self._running:
            title = self._get_active_title()
            now = time.time()
            if title and title != self._last_title:
                with self._lock:
                    self._switches.append(now)
                    self._long_switches.append(now)
                    self._trim(now)
                self._last_title = title
            time.sleep(1.0)

    def _trim(self, now):
        while self._switches and (now - self._switches[0]) > self.window_seconds:
            self._switches.popleft()
        while self._long_switches and (now - self._long_switches[0]) > self.history_seconds:
            self._long_switches.popleft()

    def get_window(self):
        with self._lock:
            n = len(self._switches)
        rate_per_min = n / (self.window_seconds / 60.0)
        return {"tab_switches_per_min": rate_per_min, "available": HAS_WIN32}

    def get_timeline(self, bin_minutes: int = 1, total_minutes: int = 10):
        """Bucket switch counts into `total_minutes/bin_minutes` bins covering
        the last `total_minutes`. Returns (labels, counts), oldest -> newest."""
        now = time.time()
        n_bins = max(1, int(total_minutes / bin_minutes))
        counts = [0] * n_bins
        with self._lock:
            times = list(self._long_switches)
        for t in times:
            age_min = (now - t) / 60.0
            bin_idx = n_bins - 1 - int(age_min / bin_minutes)
            if 0 <= bin_idx < n_bins:
                counts[bin_idx] += 1
        labels = [f"-{int((n_bins - i) * bin_minutes)}" for i in range(n_bins)]
        return labels, counts
