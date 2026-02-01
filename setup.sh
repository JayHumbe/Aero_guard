#!/bin/bash
# AeroGuard Setup Script for macOS/Linux
# Run this script to set up the entire project

echo ""
echo "========================================"
echo "  AeroGuard - Complete Setup Script"
echo "========================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    echo "Please install Python 3.8+ from https://www.python.org/"
    exit 1
fi

# Check Node.js
if ! command -v node &> /dev/null; then
    echo "Error: Node.js is not installed"
    echo "Please install Node.js 16+ from https://nodejs.org/"
    exit 1
fi

echo "[1/5] Python and Node.js found - proceeding..."
echo ""

# Backend Setup
echo "[2/5] Setting up Backend..."
echo "Installing Python dependencies..."
pip3 install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "Error: Failed to install Python dependencies"
    exit 1
fi

if [ ! -f .env ]; then
    echo "Creating .env from .env.example..."
    cp .env.example .env
fi
echo "Backend setup complete!"
echo ""

# Frontend Setup
echo "[3/5] Setting up Frontend..."
cd frontend
echo "Installing Node dependencies..."
npm install
if [ $? -ne 0 ]; then
    echo "Error: Failed to install Node dependencies"
    exit 1
fi

if [ ! -f .env.local ]; then
    echo "Creating .env.local from .env.example..."
    cp .env.example .env.local
fi
cd ..
echo "Frontend setup complete!"
echo ""

# Summary
echo "[4/5] Setup Summary"
echo ""
echo "✓ Backend dependencies installed"
echo "✓ Environment files created"
echo "✓ Frontend dependencies installed"
echo ""

# Instructions
echo "[5/5] Next Steps"
echo ""
echo "1. START BACKEND (in Terminal 1):"
echo "   python3 api.py"
echo ""
echo "2. START FRONTEND (in Terminal 2, from project root):"
echo "   cd frontend"
echo "   npm run dev"
echo ""
echo "3. OPEN BROWSER:"
echo "   Frontend: http://localhost:3000"
echo "   API: http://localhost:8000"
echo "   API Docs: http://localhost:8000/docs"
echo ""
echo "4. (OPTIONAL) FETCH REAL DATA:"
echo "   python3 get_data.py"
echo ""
echo "========================================"
echo "Setup complete! See INSTALLATION.md for more details."
echo "========================================"
echo ""
