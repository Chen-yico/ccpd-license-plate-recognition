@echo off
cd /d "%~dp0"
if not defined LPR_PROFILE if exist "data\full\results.json" if exist "data\full\models\plate_cnn.pt" set "LPR_PROFILE=full"
if not exist ".venv\Scripts\python.exe" (
    uv venv --python 3.12 .venv || exit /b 1
)
if not exist ".venv\Lib\site-packages\ultralytics" (
    uv pip install --python .venv\Scripts\python.exe -r requirements-win.lock || exit /b 1
)
set "YOLO_CONFIG_DIR=%CD%\data\processed\ultralytics"
set "YOLO_OFFLINE=true"
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
