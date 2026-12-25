@echo off
cd /d "%~dp0"
if not defined LPR_PROFILE set "LPR_PROFILE=full"
if not exist ".venv\Scripts\python.exe" (
    uv venv --python 3.12 .venv || exit /b 1
)
if not exist ".venv\Lib\site-packages\ultralytics" (
    uv pip install --python .venv\Scripts\python.exe -r requirements-win.lock || exit /b 1
)
if /i "%LPR_PROFILE%"=="full" (
    ".venv\Scripts\python.exe" scripts\install_models.py
    if errorlevel 1 (
        pause
        exit /b 1
    )
    set "LPR_PROFILE=full"
)
set "YOLO_CONFIG_DIR=%CD%\data\processed\ultralytics"
set "YOLO_OFFLINE=true"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
