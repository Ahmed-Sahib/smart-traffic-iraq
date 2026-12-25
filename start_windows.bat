@echo off
setlocal
cd /d "%~dp0"
title Iraq Smart Traffic - University AI Application
echo AI-Powered Smart Traffic Management System for Iraq
echo.
if exist ".venv\Scripts\python.exe" goto install
python -c "import sys; assert sys.version_info >= (3,10)" >nul 2>nul
if not errorlevel 1 (
    python -m venv .venv
) else (
    py -3 -c "import sys; assert sys.version_info >= (3,10)" >nul 2>nul
    if errorlevel 1 goto no_python
    py -3 -m venv .venv
)
if errorlevel 1 goto failed
:install
echo Checking and installing project dependencies. First setup can take several minutes.
".venv\Scripts\python.exe" -m pip install --no-compile -r requirements.txt
if errorlevel 1 goto failed
if exist "models\yolov8n.pt" goto launch
echo Downloading the official pretrained YOLOv8n model for video analysis...
".venv\Scripts\python.exe" scripts\download_model.py
if errorlevel 1 echo Model download was unavailable. Demo mode is ready; retry download in Video intelligence later.
:launch
echo.
echo Starting the local dashboard - keep this window open. Press Ctrl+C to stop.
".venv\Scripts\python.exe" scripts\launch.py
if errorlevel 1 goto failed
exit /b 0
:no_python
echo Python 3.10 or newer is required. Install Python 3.12 from python.org and enable Add Python to PATH.
pause
exit /b 1
:failed
echo.
echo Setup or startup failed. Review the error above. See README.md for troubleshooting.
pause
exit /b 1
