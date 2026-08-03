#!/usr/bin/env bash
# =============================================================================
# Setup Script for Plant Disease Detection System (Linux/macOS)
# =============================================================================

set -e

echo "🌿 Setting up Plant Disease Detection System environment..."

# Determine python command
if command -v python3 &>/dev/null; then
    PYTHON_CMD="python3"
elif command -v python &>/dev/null; then
    PYTHON_CMD="python"
else
    echo "❌ Error: Python is not installed or not available in PATH."
    exit 1
fi

# Create virtual environment if it does not exist
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment (.venv)..."
    $PYTHON_CMD -m venv .venv
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip and install requirements
echo "📥 Installing dependencies from requirements.txt..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Run verification script
echo "🔍 Running environment and TensorFlow/GPU verification..."
python setup.py --skip-install

echo "✅ Setup finished!"
