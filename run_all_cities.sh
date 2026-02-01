#!/bin/bash
# AeroGuard - Multi-City Pipeline Script
# Fetches real data and trains models for all major cities
# Run this in the project root directory

echo ""
echo "========================================"
echo "  AeroGuard - Multi-City Data Pipeline"
echo "========================================"
echo ""
echo "This will fetch real data from OpenAQ and train models for all cities."
echo "Estimated time: 10-15 minutes depending on internet speed."
echo ""

CITIES=("Delhi" "Mumbai" "Bangalore" "Chennai" "Kolkata" "Beijing" "Shanghai" "Los Angeles" "New York" "London" "Paris" "Tokyo" "Sydney" "Dubai" "Singapore")
TOTAL=${#CITIES[@]}

echo "Processing $TOTAL cities..."
echo ""

COUNTER=0
for CITY in "${CITIES[@]}"; do
    ((COUNTER++))
    echo ""
    echo "[$COUNTER/$TOTAL] Processing $CITY..."
    echo "============================================"
    python3 run_pipeline.py --city "$CITY" --days 30
    
    if [ $? -eq 0 ]; then
        echo "✓ $CITY completed successfully"
    else
        echo "ERROR: Failed to process $CITY"
        echo "Continuing with next city..."
    fi
done

echo ""
echo "========================================"
echo "All cities processed!"
echo "========================================"
echo ""
echo "Data Summary:"
echo "- Processed cities: $TOTAL"
echo "- Data location: data/processed/"
echo "- Models location: models/"
echo ""
echo "You can now:"
echo "1. Test with any city in the dashboard"
echo "2. Check data/processed/ for individual city data"
echo "3. Check models/model_accuracy.csv for accuracy metrics"
echo ""
