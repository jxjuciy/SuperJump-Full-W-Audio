@echo off
setlocal
cd /d "%~dp0"
set "VENV_DIR=.venv311"

if not exist "%VENV_DIR%\Scripts\python.exe" (
    py -3.11 -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo Could not create the Python environment. Install Python 3.11 first.
        pause
        exit /b 1
    )
)

"%VENV_DIR%\Scripts\python.exe" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 11) else 1)"
if errorlevel 1 (
    echo The .venv311 environment must use Python 3.11. Remove it and run this file again.
    pause
    exit /b 1
)

"%VENV_DIR%\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo Could not install project requirements. Check your internet connection.
    pause
    exit /b 1
)

"%VENV_DIR%\Scripts\python.exe" main.py
if errorlevel 1 pause
