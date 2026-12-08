import time
from collections import deque
from fusion_engine import AdaptiveFatigueEngine


class BrowserFatigueEngine(AdaptiveFatigueEngine):

    def _init_db(self):
        self._history = deque(maxlen=200)

    def _load_baseline(self, user_id):
        return self._ema_cache.get(user_id, 0.3)

    def _save_baseline(self, user_id, val):
        self._ema_cache[user_id] = val

    def _log(self, user_id, raw, ema, label):
        self._history.append(
            (time.time(), user_id, raw, ema, label)
        )

    def get_history(self, user_id="default", limit=200):
        rows = [
            (ts, raw, ema, label)
            for ts, uid, raw, ema, label in self._history
            if uid == user_id
        ]
        return rows[-limit:]
