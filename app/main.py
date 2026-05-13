from __future__ import annotations

import asyncio
import json
import time
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).parent / "static"

from app.capture import loop
from app.config import settings
from app.detectors import GESTURE_MODEL_PATH, VALID_MODES, Detectors
from app.state import state

GESTURE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)

_analyze_detectors: Detectors | None = None


def _ensure_gesture_model() -> None:
    if GESTURE_MODEL_PATH.exists():
        return
    GESTURE_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[neural-follow] downloading gesture model -> {GESTURE_MODEL_PATH}")
    urllib.request.urlretrieve(GESTURE_MODEL_URL, GESTURE_MODEL_PATH)
    print("[neural-follow] gesture model downloaded")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _analyze_detectors
    _ensure_gesture_model()
    _analyze_detectors = Detectors(video_mode=False)
    loop.start()
    try:
        yield
    finally:
        loop.stop()
        if _analyze_detectors is not None:
            _analyze_detectors.close()


app = FastAPI(title="neural-follow", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/health")
def health():
    return {
        "running": state.running,
        "mode": state.mode,
        "camera_index": settings.camera_index,
        "last_error": state.last_error,
    }


@app.get("/state")
def get_state():
    _, result = state.snapshot()
    return {"running": state.running, "mode": state.mode, "result": result}


@app.get("/frame")
def get_frame():
    jpeg, _ = state.snapshot()
    if jpeg is None:
        raise HTTPException(503, "no frame yet")
    return Response(jpeg, media_type="image/jpeg")


@app.post("/control/start")
def control_start():
    loop.start()
    time.sleep(0.3)
    return {"running": state.running, "last_error": state.last_error}


@app.post("/control/stop")
def control_stop():
    loop.stop()
    return {"running": state.running}


@app.post("/control/mode/{mode}")
def control_mode(mode: str):
    if mode not in VALID_MODES:
        raise HTTPException(400, f"mode must be one of {VALID_MODES}")
    state.mode = mode
    return {"mode": state.mode}


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    mode: str = Query(default=None),
    draw: bool = Query(default=False),
):
    use_mode = mode or state.mode
    if use_mode not in VALID_MODES:
        raise HTTPException(400, f"mode must be one of {VALID_MODES}")
    if _analyze_detectors is None:
        raise HTTPException(503, "detectors not ready")

    data = await file.read()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image")

    img, result = _analyze_detectors.process(img, use_mode, draw=draw)

    if draw:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality])
        if not ok:
            raise HTTPException(500, "failed to encode result image")
        return Response(buf.tobytes(), media_type="image/jpeg")

    return result


def _mjpeg_generator():
    boundary = b"--frame"
    interval = 1.0 / max(settings.target_fps, 1)
    while True:
        jpeg, _ = state.snapshot()
        if jpeg is not None:
            yield boundary + b"\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        time.sleep(interval)


@app.get("/stream")
def stream():
    return StreamingResponse(_mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws")
async def ws_results(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            _, result = state.snapshot()
            await websocket.send_text(json.dumps(result))
            await asyncio.sleep(1 / 15)
    except WebSocketDisconnect:
        return


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/draw")
def draw_page():
    return FileResponse(STATIC_DIR / "draw.html")
