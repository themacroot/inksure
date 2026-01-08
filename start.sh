#!/bin/bash

# SigNet API Startup Script
# This script checks dependencies and starts the API

echo "============================================================"
echo "  SigNet - Signature Verification API"
echo "============================================================"
echo ""

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "❌ Error: Python is not installed"
    exit 1
fi

echo "✓ Python found: $(python --version)"

# Check if pip is installed
if ! command -v pip &> /dev/null; then
    echo "❌ Error: pip is not installed"
    exit 1
fi

echo "✓ pip found"

# Check if required packages are installed
echo ""
echo "Checking dependencies..."

MISSING_DEPS=0

for package in fastapi uvicorn torch torchvision opencv-python pyyaml; do
    if ! python -c "import ${package//-/_}" &> /dev/null; then
        echo "❌ Missing: $package"
        MISSING_DEPS=1
    else
        echo "✓ $package"
    fi
done

# Install dependencies if missing
if [ $MISSING_DEPS -eq 1 ]; then
    echo ""
    echo "Installing missing dependencies..."
    pip install -r requirements.txt

    if [ $? -ne 0 ]; then
        echo "❌ Error: Failed to install dependencies"
        exit 1
    fi
    echo "✓ All dependencies installed"
fi

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p logs models

echo "✓ Directories created"

# Check configuration
if [ ! -f "config/model_config.yaml" ]; then
    echo "❌ Error: Configuration file not found: config/model_config.yaml"
    exit 1
fi

echo "✓ Configuration found"

# Start the API
echo ""
echo "============================================================"
echo "  Starting SigNet API..."
echo "============================================================"
echo ""
echo "API will be available at:"
echo "  - http://localhost:8000"
echo "  - Documentation: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Run the API
python main.py

