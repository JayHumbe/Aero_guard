@echo off
REM AeroGuard Setup Script for Windows
REM Run this script to set up the entire project

echo.
echo ========================================
echo   AeroGuard - Complete Setup Script
echo ========================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

REM Check Node.js
node --version >nul 2>&1
if errorlevel 1 (
    echo Error: Node.js is not installed or not in PATH
    echo Please install Node.js 16+ from https://nodejs.org/
    pause
    exit /b 1
)

echo [1/5] Python and Node.js found - proceeding...
echo.

REM Backend Setup
echo [2/5] Setting up Backend...
echo Installing Python dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo Error: Failed to install Python dependencies
    pause
    exit /b 1
)

if not exist .env (
    echo Creating .env from .env.example...
    copy .env.example .env
)
echo Backend setup complete!
echo.

REM Frontend Setup
echo [3/5] Setting up Frontend...
cd frontend
echo Installing Node dependencies...
call npm install
if errorlevel 1 (
    echo Error: Failed to install Node dependencies
    pause
    exit /b 1
)

if not exist .env.local (
    echo Creating .env.local from .env.example...
    copy .env.example .env.local
)
cd ..
echo Frontend setup complete!
echo.

REM Summary
echo [4/5] Setup Summary
echo.
echo ✓ Backend dependencies installed
echo ✓ Environment files created
echo ✓ Frontend dependencies installed
echo.

REM Instructions
echo [5/5] Next Steps
echo.
echo 1. START BACKEND (in PowerShell or Command Prompt):
echo    python api.py
echo.
echo 2. START FRONTEND (in another terminal, navigate to project root):
echo    cd frontend
echo    npm run dev
echo.
echo 3. OPEN BROWSER:
echo    Frontend: http://localhost:3000
echo    API: http://localhost:8000
echo    API Docs: http://localhost:8000/docs
echo.
echo 4. (OPTIONAL) FETCH REAL DATA:
echo    python get_data.py
echo.
echo ========================================
echo Setup complete! See INSTALLATION.md for more details.
echo ========================================
echo.

pause
