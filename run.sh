#!/usr/bin/env bash
# Launcher for the Flash Flood Rerouting Engine (Unix/Linux/macOS)

set -euo pipefail

# Check for Python
if ! command -v python3 &>/dev/null; then
    echo "ERROR: Python 3 is not installed or not in PATH" >&2
    exit 1
fi

echo "Checking for virtual environment..."
if [ -d .venv/bin ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
else
    echo "No virtual environment found. Creating one..."
    python3 -m venv .venv
    echo "Activating created virtual environment..."
    source .venv/bin/activate
    echo "Installing dependencies..."
    pip install --upgrade pip
    pip install -r requirements.txt
fi

echo "Starting Streamlit dashboard..."
streamlit run app.py