@echo off
setlocal
cd /d "%~dp0"
if not exist .venv (
    echo [error] Run run.bat first to create the venv and install deps.
    exit /b 1
)
call .venv\Scripts\activate.bat
python scripts\check_camera.py
pause
