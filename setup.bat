@echo off
REM =============================================================================
REM Setup Script for Plant Disease Detection System (Windows Batch)
REM =============================================================================

echo 🌿 Setting up Plant Disease Detection System environment...

IF NOT EXIST ".venv" (
    echo 📦 Creating virtual environment (.venv)...
    python -m venv .venv
    IF %ERRORLEVEL% NEQ 0 (
        echo ❌ Failed to create virtual environment. Ensure Python is in your PATH.
        exit /b %ERRORLEVEL%
    )
)

echo 🔄 Activating virtual environment...
call .venv\Scripts\activate.bat

echo 📥 Installing dependencies from requirements.txt...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo 🔍 Running environment and TensorFlow/GPU verification...
python setup.py --skip-install

echo ✅ Setup finished!
