@echo off
setlocal
cd /d "%~dp0"
title GateLog
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
    echo GateLog needs Python 3.10 or newer from python.org.
    pause
    exit /b 1
)
%PY% -c "import numpy, PIL, cv2" >nul 2>nul
if errorlevel 1 (
    echo Installing NumPy, Pillow and OpenCV. This happens only once.
    %PY% -m pip install -r requirements.txt
)
%PY% main.py
if errorlevel 1 pause
