@echo off
REM AeroGuard - Multi-City Pipeline Script
REM Fetches real data and trains models for all major cities
REM Run this in the project root directory

setlocal enabledelayedexpansion

echo.
echo ========================================
echo  AeroGuard - Multi-City Data Pipeline
echo ========================================
echo.
echo This will fetch real data from OpenAQ and train models for all cities.
echo Estimated time: 10-15 minutes depending on internet speed.
echo.

set CITIES=Delhi Mumbai Bangalore Chennai Kolkata Beijing Shanghai Los Angeles New York London Paris Tokyo Sydney Dubai Singapore

set COUNT=0
for %%C in (%CITIES%) do (
    set /a COUNT+=1
)

echo Processing %COUNT% cities...
echo.

setlocal enabledelayedexpansion
set COUNTER=0

for %%C in (%CITIES%) do (
    set /a COUNTER+=1
    echo.
    echo [!COUNTER!/%COUNT%] Processing %%C...
    echo ============================================
    python run_pipeline.py --city %%C --days 30
    if errorlevel 1 (
        echo ERROR: Failed to process %%C
        echo Continuing with next city...
    ) else (
        echo ✓ %%C completed successfully
    )
)

echo.
echo ========================================
echo All cities processed!
echo ========================================
echo.
echo Data Summary:
echo - Processed cities: %COUNT%
echo - Data location: data/processed/
echo - Models location: models/
echo.
echo You can now:
echo 1. Test with any city in the dashboard
echo 2. Check data/processed/ for individual city data
echo 3. Check models/model_accuracy.csv for accuracy metrics
echo.
pause
