from __future__ import annotations

import threading
import time

import cv2

from app.config import settings
from app.detectors import Detectors
from app.state import state


class CaptureLoop:
    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        state.running = False

    def _open_camera(self) -> cv2.VideoCapture | None:
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(settings.camera_index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.frame_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.frame_height)
                cap.set(cv2.CAP_PROP_FPS, settings.target_fps)
                return cap
            cap.release()
        return None

    def _run(self) -> None:
        cap = self._open_camera()
        if cap is None:
            state.last_error = f"camera index {settings.camera_index} could not be opened"
            state.running = False
            return

        state.last_error = None
        state.running = True
        detectors = Detectors()
        frame_interval = 1.0 / max(settings.target_fps, 1)

        try:
            while not self._stop.is_set():
                t0 = time.time()
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.01)
                    continue

                frame = cv2.flip(frame, 1)
                frame, result = detectors.process(frame, state.mode, draw=True)
                result["ts"] = time.time()

                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality])
                if ok:
                    state.update(buf.tobytes(), result)

                dt = time.time() - t0
                if dt < frame_interval:
                    time.sleep(frame_interval - dt)
        finally:
            detectors.close()
            cap.release()
            state.running = False


loop = CaptureLoop()
