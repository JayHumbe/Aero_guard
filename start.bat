@echo off
echo Starting AeroGuard Full Stack...
echo.

echo [1/2] Starting Python Backend API...
start cmd /k "cd /d %~dp0 && python api.py"
timeout /t 3 /nobreak >nul

echo [2/2] Starting Next.js Frontend...
start cmd /k "cd /d %~dp0frontend && npm run dev"

echo.
echo ========================================
echo AeroGuard is starting!
echo ========================================
echo Backend API: http://localhost:8000
echo Frontend:    http://localhost:3000
echo ========================================
echo.
echo Press any key to stop all services...
pause >nul

taskkill /F /FI "WINDOWTITLE eq *api.py*"
taskkill /F /FI "WINDOWTITLE eq *npm run dev*"
