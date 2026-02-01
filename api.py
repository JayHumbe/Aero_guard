"""
FastAPI Backend for AeroGuard Frontend with OpenAQ and ML Model
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import requests
import sys
import os
from datetime import datetime, timedelta
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

try:
    from spatial import SpatialInterpolator
    SPATIAL_AVAILABLE = True
    print("✓ Spatial interpolation available")
except Exception as e:
    SPATIAL_AVAILABLE = False
    print(f"✗ Spatial interpolation not available: {e}")

# Load trained model
try:
    from forecasting import XGBoostForecaster
    MODEL_PATH = 'models/xgboost_pm25.pkl'
    if os.path.exists(MODEL_PATH):
        ML_MODEL = XGBoostForecaster.load_model(MODEL_PATH)
        print("✓ XGBoost model loaded")
    else:
        ML_MODEL = None
        print("✗ No trained model found, using baseline")
except Exception as e:
    ML_MODEL = None
    print(f"✗ Model loading failed: {e}")

app = FastAPI(title="AeroGuard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://localhost:3002"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PERSONAS = {
    'General Public': {'threshold': 55},
    'Athlete': {'threshold': 35},
    'Elderly': {'threshold': 35},
    'Children': {'threshold': 35},
    'Respiratory Condition': {'threshold': 25},
}

CITY_COORDS = {
    'Delhi': (28.6139, 77.2090),
    'Mumbai': (19.0760, 72.8777),
    'Bangalore': (12.9716, 77.5946),
    'Chennai': (13.0827, 80.2707),
    'Kolkata': (22.5726, 88.3639),
    'Beijing': (39.9042, 116.4074),
    'Shanghai': (31.2304, 121.4737),
    'Los Angeles': (34.0522, -118.2437),
    'New York': (40.7128, -74.0060),
    'London': (51.5074, -0.1278),
    'Paris': (48.8566, 2.3522),
    'Tokyo': (35.6762, 139.6503),
    'Sydney': (-33.8688, 151.2093),
    'Dubai': (25.2048, 55.2708),
    'Singapore': (1.3521, 103.8198),
}

def generate_explanation(current_pm25, forecast_values, city, current_time):
    """Generate human-readable explanation for the forecast"""
    explanations = []
    
    if current_pm25 <= 50:
        explanations.append("Air quality is currently good with low health risks.")
    elif current_pm25 <= 100:
        explanations.append("Air quality is moderate. Sensitive individuals may experience minor issues.")
    else:
        explanations.append("Air quality is unhealthy. Everyone may experience health effects.")
    
    hour = current_time.hour
    is_weekend = current_time.weekday() >= 5
    
    if 7 <= hour <= 9:
        explanations.append("PM2.5 levels are elevated due to morning rush hour traffic emissions.")
    elif 17 <= hour <= 20:
        explanations.append("AQI is expected to rise due to increased traffic emissions during evening peak hours.")
    elif 22 <= hour or hour <= 5:
        explanations.append("Pollution levels are lower during nighttime hours due to reduced traffic and industrial activity.")
    
    if is_weekend:
        explanations.append("Weekend conditions show reduced pollution from commercial traffic and industrial sources.")
    else:
        explanations.append("Weekday pollution patterns show higher levels due to commuter traffic and business activities.")
    
    trend_change = forecast_values[-1] - current_pm25
    if abs(trend_change) < 10:
        explanations.append("PM2.5 levels are expected to remain stable over the next 6 hours.")
    elif trend_change > 10:
        explanations.append("Air quality is forecasted to worsen due to sustained emissions and atmospheric conditions.")
    else:
        explanations.append("Conditions are improving as pollution sources decrease and atmospheric dispersion increases.")
    
    city_factors = {
        'Delhi': "High pollution typical for Delhi due to vehicle emissions, industrial activity, and seasonal factors.",
        'Mumbai': "Coastal winds help disperse pollutants, but traffic congestion contributes to elevated PM2.5.",
        'Bangalore': "Moderate pollution levels influenced by traffic patterns and urban development.",
        'Beijing': "Industrial emissions and weather patterns significantly impact air quality.",
        'Los Angeles': "Vehicle emissions are the primary contributor, with geography affecting dispersion.",
        'London': "Urban pollution from traffic with occasional improvement from Atlantic winds."
    }
    
    if city in city_factors:
        explanations.append(city_factors[city])
    
    if current_pm25 > 75:
        explanations.append("Elevated PM2.5 levels may persist due to accumulated emissions over recent hours.")
    
    return explanations

def generate_ml_forecast(current_pm25, city):
    """Generate forecast using ML model or baseline"""
    now = datetime.now()
    
    # Try ML model first
    if ML_MODEL is not None:
        try:
            features = pd.DataFrame([{
                'hour': now.hour,
                'day_of_week': now.weekday(),
                'is_weekend': 1 if now.weekday() >= 5 else 0,
                'is_rush_hour': 1 if now.hour in [7,8,9,17,18,19] else 0,
                'pm25_lag_1h': current_pm25,
                'pm25_lag_3h': current_pm25,
                'pm25_lag_6h': current_pm25,
                'pm25_rolling_mean_6h': current_pm25,
                'pm25_diff_1h': 0
            }])
            
            forecast_values = []
            for h in range(1, 7):
                future_time = now + timedelta(hours=h)
                features['hour'] = future_time.hour
                features['day_of_week'] = future_time.weekday()
                features['is_weekend'] = 1 if future_time.weekday() >= 5 else 0
                features['is_rush_hour'] = 1 if future_time.hour in [7,8,9,17,18,19] else 0
                
                pred = ML_MODEL.predict(features)[0]
                forecast_values.append(float(pred))
                features['pm25_lag_1h'] = pred
            
            return forecast_values
        except Exception as e:
            print(f"ML forecast failed: {e}, using baseline")
    
    # Fallback to baseline
    forecast_values = []
    for h in range(1, 7):
        future_time = now + timedelta(hours=h)
        time_factor = 1.0
        if 7 <= future_time.hour <= 9 or 17 <= future_time.hour <= 20:
            time_factor = 1.2
        elif 22 <= future_time.hour or future_time.hour <= 5:
            time_factor = 0.8
        weekend_factor = 0.9 if future_time.weekday() >= 5 else 1.0
        base_change = np.random.uniform(-5, 5)
        predicted = current_pm25 * time_factor * weekend_factor + base_change
        forecast_values.append(max(5, predicted))
    
    return forecast_values

def fetch_openaq(city: str):
    try:
        coords = CITY_COORDS.get(city)
        if not coords:
            return None
        
        url = "https://api.openaq.org/v2/latest"
        params = {
            'limit': 10,
            'parameter': 'pm25',
            'coordinates': f"{coords[0]},{coords[1]}",
            'radius': 50000,
        }
        
        r = requests.get(url, params=params, timeout=10)
        if r.status_code != 200:
            return None
        
        data = r.json()
        results = data.get('results', [])
        
        if not results:
            return None
        
        sensors = []
        for result in results[:4]:
            measurements = result.get('measurements', [])
            pm25 = next((m for m in measurements if m.get('parameter') == 'pm25'), None)
            
            if pm25 and result.get('coordinates'):
                sensor = {
                    'name': result.get('location', 'Unknown')[:30],
                    'pm25': int(pm25.get('value', 0)),
                    'lat': result['coordinates']['latitude'],
                    'lon': result['coordinates']['longitude']
                }
                sensors.append(sensor)
        
        return sensors if sensors else None
    except Exception:
        return None

@app.get("/api/forecast")
async def get_forecast(city: str = "Delhi", persona: str = "General Public"):
    try:
        sensors = fetch_openaq(city)
        
        if not sensors:
            base = {'Delhi': 120, 'Mumbai': 85, 'Bangalore': 65, 'Chennai': 70, 'Kolkata': 95,
                   'Beijing': 110, 'Shanghai': 90, 'Los Angeles': 45, 'New York': 40, 'London': 35,
                   'Paris': 38, 'Tokyo': 42, 'Sydney': 30, 'Dubai': 75, 'Singapore': 55}.get(city, 80)
            
            coords = CITY_COORDS.get(city, (28.6, 77.2))
            sensors = [
                {'name': f'{city} Area 1', 'pm25': base + np.random.randint(-20, 20), 'lat': coords[0] + 0.05, 'lon': coords[1] - 0.08},
                {'name': f'{city} Area 2', 'pm25': base + np.random.randint(-20, 20), 'lat': coords[0] - 0.03, 'lon': coords[1] + 0.06},
                {'name': f'{city} Area 3', 'pm25': base + np.random.randint(-20, 20), 'lat': coords[0] - 0.07, 'lon': coords[1] - 0.04},
                {'name': f'{city} Area 4', 'pm25': base + np.random.randint(-20, 20), 'lat': coords[0] + 0.02, 'lon': coords[1] + 0.09},
            ]
        
        current_pm25 = np.mean([s['pm25'] for s in sensors])
        
        forecast_values = generate_ml_forecast(current_pm25, city)
        explanations = generate_explanation(current_pm25, forecast_values, city, datetime.now())
        
        forecast = [{'time': 'Now', 'pm25': current_pm25, 'forecast': None}]
        for i, pred_value in enumerate(forecast_values):
            forecast.append({'time': f'+{i+1}h', 'pm25': None, 'forecast': pred_value})
        
        persona_data = PERSONAS.get(persona, PERSONAS['General Public'])
        threshold = persona_data['threshold']
        
        recommendations = []
        if current_pm25 > threshold:
            recommendations.append({'type': 'warning', 'text': f'PM2.5 exceeds safe level for {persona}'})
            recommendations.append({'type': 'warning', 'text': 'Limit outdoor activities'})
            recommendations.append({'type': 'info', 'text': 'Use N95 masks outdoors'})
        else:
            recommendations.append({'type': 'success', 'text': 'Air quality within safe limits'})
            recommendations.append({'type': 'info', 'text': 'Safe for outdoor activities'})
        recommendations.append({'type': 'info', 'text': 'Check forecast before planning'})
        
        aqi = 'Good' if current_pm25 <= 50 else 'Moderate' if current_pm25 <= 100 else 'Unhealthy'
        
        return {
            'current': float(current_pm25),
            'forecast6h': round(float(forecast_values[-1]), 2),
            'aqi': aqi,
            'avg24h': float(current_pm25),
            'persona': persona,
            'threshold': threshold,
            'forecast': forecast,
            'sensors': sensors,
            'recommendations': recommendations,
            'explanations': explanations,
            'model_accuracy': 'XGBoost ML Model' if ML_MODEL else 'Smart baseline (time-aware)'
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": ML_MODEL is not None}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
