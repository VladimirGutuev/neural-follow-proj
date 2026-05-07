# neural-follow

Real-time face / hand / pose tracking with **MediaPipe + OpenCV**, exposed via **FastAPI**.
Targeted at Windows 11 (Huawei Matebook 2024) — runs on CPU, no GPU required.

## Quick start (Windows)

1. Install Python **3.10, 3.11, or 3.12** (MediaPipe doesn't support 3.13 yet) — https://www.python.org/downloads/
   Tick **"Add python.exe to PATH"** in the installer.
2. Double-click `run.bat`. It will:
   - Create `.venv`
   - Install dependencies from `requirements.txt`
   - Start the server on http://127.0.0.1:8000
3. Open http://127.0.0.1:8000 in your browser. You'll see the live stream with overlays and buttons to switch modes.

If the camera page is empty, run `check_camera.bat` to find the right index, then create `.env` (copy from `.env.example`) and set `NF_CAMERA_INDEX=...`.

## Modes

- `hands` — hand landmarks + simple gesture classifier (`fist`, `point`, `peace`, `three`, `four`, `open`)
- `face` — face mesh (468+ landmarks)
- `pose` — full-body pose (33 landmarks)

Switch at runtime via the UI buttons or `POST /control/mode/{hands|face|pose}`.

## API

| Method | Path | Purpose |
|---|---|---|
| GET  | `/`                       | HTML page with live stream + controls |
| GET  | `/health`                 | Service status, camera, last error |
| GET  | `/stream`                 | MJPEG video stream with overlays |
| GET  | `/frame`                  | Latest single JPEG frame |
| GET  | `/state`                  | Latest detection result (JSON) |
| WS   | `/ws`                     | Push detection results in real time |
| POST | `/control/start`          | Start camera capture |
| POST | `/control/stop`           | Stop camera capture |
| POST | `/control/mode/{mode}`    | Set detection mode |
| POST | `/analyze`                | Analyze a user-uploaded image (multipart `file`, optional `?mode=&draw=`) |

Swagger UI: http://127.0.0.1:8000/docs

### Example: analyze a single image
```bash
curl -X POST "http://127.0.0.1:8000/analyze?mode=hands&draw=false" -F "file=@photo.jpg"
```

## Configuration

All settings via env vars (prefix `NF_`) or `.env` file. See `.env.example`.

## Project layout
```
neural-follow-proj/
  app/
    main.py        # FastAPI routes, lifespan, /analyze
    capture.py     # background camera thread
    detectors.py   # MediaPipe wrappers (hands/face/pose)
    state.py       # thread-safe shared state
    config.py      # pydantic-settings config
  scripts/
    check_camera.py
  run.bat
  check_camera.bat
  requirements.txt
```

## Troubleshooting

- **`ModuleNotFoundError: mediapipe`** — your Python is 3.13+. Reinstall 3.12 and delete `.venv` so `run.bat` recreates it.
- **Black frame / 503 on `/frame`** — camera busy in another app (Teams, Zoom, browser tab). Close it.
- **High CPU** — lower `NF_FRAME_WIDTH=480`, `NF_FRAME_HEIGHT=360`, `NF_TARGET_FPS=20`.
