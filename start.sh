#!/bin/bash

# Quick Start Script for ESRGAN Super-Resolution App
# This script helps you get started quickly

echo "🛰️  ESRGAN Super-Resolution - Quick Start"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv .venv
    echo "✅ Virtual environment created"
    echo ""
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source .venv/bin/activate
echo ""

# Install/Update dependencies
echo "📥 Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "✅ Dependencies installed"
echo ""

# Run verification
echo "🧪 Running verification tests..."
python test_setup.py
echo ""

# Ask to start the app
echo "=========================================="
read -p "Would you like to start the Streamlit app now? (y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "🚀 Starting Streamlit app..."
    echo "   The app will open in your browser at http://localhost:8501"
    echo "   Press Ctrl+C to stop the server"
    echo ""
    streamlit run app.py
else
    echo ""
    echo "To start the app later, run:"
    echo "    source .venv/bin/activate"
    echo "    streamlit run app.py"
    echo ""
fi
