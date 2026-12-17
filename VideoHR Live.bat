@echo off
rem Double-click to start VideoHR Live (webcam heart rate). Uses the project's .venv.
setlocal
set "ROOT=%~dp0"
if not exist "%ROOT%.venv\Scripts\pythonw.exe" (
    echo The Python environment was not found: "%ROOT%.venv"
    echo Set it up once - see README.md, section "Installation":
    echo     py -3.11 -m venv .venv
    echo     .venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)
rem pythonw = no console window; "start" returns immediately so this window closes.
start "" /D "%ROOT%" "%ROOT%.venv\Scripts\pythonw.exe" "%ROOT%live_app.py"
