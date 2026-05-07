@echo off
setlocal
cd /d "%~dp0"

if not exist .venv (
    echo [setup] Creating virtual environment with Python 3.12...
    py -3.12 -m venv .venv 2>nul
    if errorlevel 1 (
        echo [setup] Python 3.12 not found, falling back to 3.11...
        py -3.11 -m venv .venv 2>nul
    )
    if errorlevel 1 (
        echo [setup] Python 3.11 not found, falling back to 3.10...
        py -3.10 -m venv .venv
    )
    if errorlevel 1 (
        echo [error] Need Python 3.10, 3.11, or 3.12 installed. Get it at https://www.python.org/downloads/
        exit /b 1
    )
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

set NF_HOST=127.0.0.1
set NF_PORT=8000
echo.
echo Open http://%NF_HOST%:%NF_PORT%/  (Ctrl+C to stop)
echo.
python -m uvicorn app.main:app --host %NF_HOST% --port %NF_PORT%
