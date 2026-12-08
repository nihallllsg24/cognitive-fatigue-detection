"""
FacialTracker
-------------
Runs the webcam + MediaPipe Face Mesh in a background thread.
Only geometric ratios (EAR, MAR, PERCLOS, head pitch) are kept in memory;
raw frames are discarded immediately after processing.
"""

import time
import threading
from collections import deque

import numpy as np
import cv2
import mediapipe as mp

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
EAR_BLINK_THRESH = 0.2
LOW_LIGHT_MEAN = 25  # crude proxy for "insufficient lighting"


def _dist(a, b):
    return np.linalg.norm(np.array(a) - np.array(b))


def compute_ear(lm, idx):
    p1, p2, p3, p4, p5, p6 = [lm[i] for i in idx]
    vertical = _dist(p2, p6) + _dist(p3, p5)
    horizontal = 2.0 * _dist(p1, p4)
    return vertical / horizontal if horizontal > 0 else 0.0


def compute_mar(lm):
    top, bottom = lm[13], lm[14]
    left, right = lm[61], lm[291]
    vertical = _dist(top, bottom)
    horizontal = _dist(left, right)
    return vertical / horizontal if horizontal > 0 else 0.0


class FacialTracker:
    def __init__(self, camera_id: int = 0, window_seconds: int = 30):
        self.camera_id = camera_id
        self.window_seconds = window_seconds
        self._buffer = deque()  # (timestamp, ear, mar, pitch)
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

        self.face_detected = False
        self.last_ear = 0.30
        self.last_mar = 0.0
        self.last_fatigue_score = 0.0
        self._blink_count = 0
        self._consec_closed = 0

        self._latest_frame = None   # small RGB copy for UI preview only
        self._frame_lock = threading.Lock()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self):
        mp_face_mesh = mp.solutions.face_mesh
        cap = cv2.VideoCapture(self.camera_id)
        with mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh:
            while self._running:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue

                gray_mean = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()
                if gray_mean < LOW_LIGHT_MEAN:
                    self.face_detected = False
                    del frame
                    time.sleep(0.1)
                    continue

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = face_mesh.process(frame_rgb)
                now = time.time()

                if results.multi_face_landmarks:
                    self.face_detected = True
                    lm = [(p.x, p.y, p.z) for p in results.multi_face_landmarks[0].landmark]

                    left_ear = compute_ear(lm, LEFT_EYE)
                    right_ear = compute_ear(lm, RIGHT_EYE)
                    ear = (left_ear + right_ear) / 2.0
                    mar = compute_mar(lm)

                    self.last_ear, self.last_mar = ear, mar

                    if ear < EAR_BLINK_THRESH:
                        self._consec_closed += 1
                    else:
                        if self._consec_closed >= 3:
                            self._blink_count += 1
                        self._consec_closed = 0

                    nose, forehead = lm[1], lm[10]
                    pitch = nose[1] - forehead[1]

                    with self._lock:
                        self._buffer.append((now, ear, mar, pitch))
                        self._trim(now)

                    # draw a light overlay for the preview only
                    preview = frame.copy()
                    cv2.putText(preview, f"EAR: {ear:.3f}  MAR: {mar:.3f}",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    self.face_detected = False
                    preview = frame.copy()
                    cv2.putText(preview, "No face detected", (10, 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                preview_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
                with self._frame_lock:
                    self._latest_frame = preview_rgb  # overwritten every loop, nothing accumulates

                del frame, preview  # never keep raw capture frames beyond this loop iteration
                time.sleep(1 / 30)
        cap.release()

    def _trim(self, now):
        while self._buffer and (now - self._buffer[0][0]) > self.window_seconds:
            self._buffer.popleft()

    def get_window(self):
        with self._lock:
            data = list(self._buffer)
        if not data:
            return None

        ears = np.array([d[1] for d in data])
        mars = np.array([d[2] for d in data])
        pitches = np.array([d[3] for d in data])
        perclos = float(np.mean(ears < EAR_BLINK_THRESH)) * 100.0

        return {
            "avg_ear": float(np.mean(ears)),
            "std_ear": float(np.std(ears)),
            "avg_mar": float(np.mean(mars)),
            "perclos": perclos,
            "blink_count": self._blink_count,
            "head_pitch": float(np.mean(pitches)),
            "face_detected": self.face_detected,
        }

    def get_frame(self):
        """Latest camera frame (RGB numpy array) for UI display, or None."""
        with self._frame_lock:
            return None if self._latest_frame is None else self._latest_frame.copy()


if __name__ == "__main__":
    ft = FacialTracker()
    ft.start()
    print("Look at your webcam for 30+ seconds... (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(5)
            print(ft.get_window())
    except KeyboardInterrupt:
        ft.stop()