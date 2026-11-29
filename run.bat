@echo off
REM Launcher for the Flash Flood Rerouting Engine (Windows)

WHERE python >nul 2>nul
IF %ERRORLEVEL% NEQ 0 (
    echo ERROR: Python is not installed or not in PATH
    exit /b 1
)

echo Checking for virtual environment...
IF EXIST .venv\Scripts\activate.bat (
    echo Activating virtual environment...
    call .venv\Scripts\activate.bat
) ELSE (
    echo No virtual environment found. Creating one...
    python -m venv .venv
    echo Activating created virtual environment...
    call .venv\Scripts\activate.bat
    echo Installing dependencies...
    pip install --upgrade pip
    pip install -r requirements.txt
)

echo Starting Streamlit dashboard...
streamlit run app.py

pause