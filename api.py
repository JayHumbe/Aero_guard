"""
FastAPI Backend for AeroGuard Frontend with OpenAQ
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
    print("âœ“ Spatial interpolation available")
except Exception as e:
    SPATIAL_AVAILABLE = False
    print(f"âœ— Spatial interpolation not available: {e}")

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
    
    # Analyze current AQI level
    if current_pm25 <= 50:
        explanations.append("Air quality is currently good with low health risks.")
    elif current_pm25 <= 100:
        explanations.append("Air quality is moderate. Sensitive individuals may experience minor issues.")
    else:
        explanations.append("Air quality is unhealthy. Everyone may experience health effects.")
    
    # Time-based factors
    hour = current_time.hour
    is_weekend = current_time.weekday() >= 5
    
    # Rush hour analysis
    if 7 <= hour <= 9:
        explanations.append("PM2.5 levels are elevated due to morning rush hour traffic emissions.")
    elif 17 <= hour <= 20:
        explanations.append("AQI is expected to rise due to increased traffic emissions during evening peak hours.")
    elif 22 <= hour or hour <= 5:
        explanations.append("Pollution levels are lower during nighttime hours due to reduced traffic and industrial activity.")
    
    # Weekend vs weekday
    if is_weekend:
        explanations.append("Weekend conditions show reduced pollution from commercial traffic and industrial sources.")
    else:
        explanations.append("Weekday pollution patterns show higher levels due to commuter traffic and business activities.")
    
    # Forecast trend analysis
    trend_change = forecast_values[-1] - current_pm25
    if abs(trend_change) < 10:
        explanations.append("PM2.5 levels are expected to remain stable over the next 6 hours.")
    elif trend_change > 10:
        explanations.append("Air quality is forecasted to worsen due to sustained emissions and atmospheric conditions.")
    else:
        explanations.append("Conditions are improving as pollution sources decrease and atmospheric dispersion increases.")
    
    # City-specific factors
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
    
    # Persistence analysis
    if current_pm25 > 75:
        explanations.append("Elevated PM2.5 levels may persist due to accumulated emissions over recent hours.")
    
    return explanations

def generate_ml_forecast(current_pm25, city):
    """Generate forecast using smart baseline"""
    now = datetime.now()
    forecast_values = []
    
    for h in range(1, 7):
        future_time = now + timedelta(hours=h)
        
        # Time-based adjustments
        time_factor = 1.0
        if 7 <= future_time.hour <= 9 or 17 <= future_time.hour <= 20:  # Rush hours
            time_factor = 1.2
        elif 22 <= future_time.hour or future_time.hour <= 5:  # Night
            time_factor = 0.8
        
        # Weekend factor
        weekend_factor = 0.9 if future_time.weekday() >= 5 else 1.0
        
        # Gradual change with some noise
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
        # Try OpenAQ first
        sensors = fetch_openaq(city)
        
        # Fallback to mock data
        if not sensors:
            base = {'Delhi': 120, 'Mumbai': 85, 'Bangalore': 65, 'Chennai': 70, 'Kolkata': 95,
                   'Beijing': 110, 'Shanghai': 90, 'Los Angeles': 45, 'New York': 40, 'London': 35,
                   'Paris': 38, 'Tokyo': 42, 'Sydney': 30, 'Dubai': 75, 'Singapore': 55}.get(city, 80)
            
            coords = CITY_COORDS.get(city, (28.6, 77.2))
            
            city_areas = {
                'Delhi': [
                    {'name': 'Connaught Place', 'lat': 28.6315, 'lon': 77.2167},
                    {'name': 'Rohini', 'lat': 28.7041, 'lon': 77.1025},
                    {'name': 'Dwarka', 'lat': 28.5921, 'lon': 77.0460},
                    {'name': 'Nehru Place', 'lat': 28.5494, 'lon': 77.2500}
                ],
                'Mumbai': [
                    {'name': 'Bandra', 'lat': 19.0596, 'lon': 72.8295},
                    {'name': 'Andheri', 'lat': 19.1136, 'lon': 72.8697},
                    {'name': 'Colaba', 'lat': 18.9067, 'lon': 72.8147},
                    {'name': 'Powai', 'lat': 19.1197, 'lon': 72.9056}
                ],
                'Bangalore': [
                    {'name': 'Koramangala', 'lat': 12.9279, 'lon': 77.6271},
                    {'name': 'Whitefield', 'lat': 12.9698, 'lon': 77.7499},
                    {'name': 'Indiranagar', 'lat': 12.9719, 'lon': 77.6412},
                    {'name': 'Electronic City', 'lat': 12.8456, 'lon': 77.6603}
                ]
            }
            
            if city in city_areas:
                areas = city_areas[city]
                sensors = [
                    {'name': area['name'], 'pm25': base + np.random.randint(-20, 20), 
                     'lat': area['lat'], 'lon': area['lon']} for area in areas
                ]
            else:
                area_names = {
                    'Chennai': ['T Nagar', 'Anna Nagar', 'Velachery', 'Adyar'],
                    'Kolkata': ['Park Street', 'Salt Lake', 'Howrah', 'Ballygunge'],
                    'Beijing': ['Chaoyang', 'Haidian', 'Dongcheng', 'Xicheng'],
                    'Shanghai': ['Pudong', 'Huangpu', 'Jingan', 'Xuhui'],
                    'Los Angeles': ['Downtown', 'Santa Monica', 'Hollywood', 'Venice'],
                    'New York': ['Manhattan', 'Brooklyn', 'Queens', 'Bronx'],
                    'London': ['Westminster', 'Camden', 'Greenwich', 'Kensington'],
                    'Paris': ['Champs-Elysees', 'Montmartre', 'Le Marais', 'Latin Quarter'],
                    'Tokyo': ['Shibuya', 'Shinjuku', 'Ginza', 'Akihabara'],
                    'Sydney': ['CBD', 'Bondi', 'Manly', 'Parramatta'],
                    'Dubai': ['Downtown', 'Marina', 'Deira', 'Jumeirah'],
                    'Singapore': ['Orchard', 'Marina Bay', 'Chinatown', 'Sentosa'],
                }
                
                names = area_names.get(city, [f'{city} Area {i+1}' for i in range(4)])
                sensors = [
                    {'name': names[0], 'pm25': base + np.random.randint(-20, 20), 'lat': coords[0] + 0.05, 'lon': coords[1] - 0.08},
                    {'name': names[1], 'pm25': base + np.random.randint(-20, 20), 'lat': coords[0] - 0.03, 'lon': coords[1] + 0.06},
                    {'name': names[2], 'pm25': base + np.random.randint(-20, 20), 'lat': coords[0] - 0.07, 'lon': coords[1] - 0.04},
                    {'name': names[3], 'pm25': base + np.random.randint(-20, 20), 'lat': coords[0] + 0.02, 'lon': coords[1] + 0.09},
                ]
        
        current_pm25 = np.mean([s['pm25'] for s in sensors])
        
        # Generate forecast and explanations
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
            'model_accuracy': 'Smart baseline (time-aware)'
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/heatmap")
async def get_heatmap(city: str = "Delhi", resolution: int = 20):
    """Generate spatial interpolation heatmap data"""
    try:
        sensors = fetch_openaq(city)
        
        if not sensors:
            base = {'Delhi': 120, 'Mumbai': 85, 'Bangalore': 65}.get(city, 80)
            coords = CITY_COORDS.get(city, (28.6, 77.2))
            city_areas = {
                'Delhi': [
                    {'name': 'CP', 'lat': 28.6315, 'lon': 77.2167, 'pm25': base + np.random.randint(-20, 20)},
                    {'name': 'Rohini', 'lat': 28.7041, 'lon': 77.1025, 'pm25': base + np.random.randint(-20, 20)},
                    {'name': 'Dwarka', 'lat': 28.5921, 'lon': 77.0460, 'pm25': base + np.random.randint(-20, 20)},
                    {'name': 'Nehru Place', 'lat': 28.5494, 'lon': 77.2500, 'pm25': base + np.random.randint(-20, 20)}
                ],
                'Mumbai': [
                    {'name': 'Bandra', 'lat': 19.0596, 'lon': 72.8295, 'pm25': base + np.random.randint(-20, 20)},
                    {'name': 'Andheri', 'lat': 19.1136, 'lon': 72.8697, 'pm25': base + np.random.randint(-20, 20)},
                    {'name': 'Colaba', 'lat': 18.9067, 'lon': 72.8147, 'pm25': base + np.random.randint(-20, 20)},
                    {'name': 'Powai', 'lat': 19.1197, 'lon': 72.9056, 'pm25': base + np.random.randint(-20, 20)}
                ],
                'Bangalore': [
                    {'name': 'Koramangala', 'lat': 12.9279, 'lon': 77.6271, 'pm25': base + np.random.randint(-20, 20)},
                    {'name': 'Whitefield', 'lat': 12.9698, 'lon': 77.7499, 'pm25': base + np.random.randint(-20, 20)},
                    {'name': 'Indiranagar', 'lat': 12.9719, 'lon': 77.6412, 'pm25': base + np.random.randint(-20, 20)},
                    {'name': 'Electronic City', 'lat': 12.8456, 'lon': 77.6603, 'pm25': base + np.random.randint(-20, 20)}
                ],
                'London': [
                    {'name': 'Westminster', 'lat': 51.4975, 'lon': -0.1357, 'pm25': base + np.random.randint(-10, 10)},
                    {'name': 'Camden', 'lat': 51.5390, 'lon': -0.1426, 'pm25': base + np.random.randint(-10, 10)},
                    {'name': 'Greenwich', 'lat': 51.4826, 'lon': 0.0077, 'pm25': base + np.random.randint(-10, 10)},
                    {'name': 'Kensington', 'lat': 51.4991, 'lon': -0.1938, 'pm25': base + np.random.randint(-10, 10)}
                ],
                'Paris': [
                    {'name': 'Champs-Elysees', 'lat': 48.8698, 'lon': 2.3078, 'pm25': base + np.random.randint(-10, 10)},
                    {'name': 'Montmartre', 'lat': 48.8867, 'lon': 2.3431, 'pm25': base + np.random.randint(-10, 10)},
                    {'name': 'Le Marais', 'lat': 48.8566, 'lon': 2.3522, 'pm25': base + np.random.randint(-10, 10)},
                    {'name': 'Latin Quarter', 'lat': 48.8534, 'lon': 2.3488, 'pm25': base + np.random.randint(-10, 10)}
                ],
                'New York': [
                    {'name': 'Manhattan', 'lat': 40.7831, 'lon': -73.9712, 'pm25': base + np.random.randint(-10, 10)},
                    {'name': 'Brooklyn', 'lat': 40.6782, 'lon': -73.9442, 'pm25': base + np.random.randint(-10, 10)},
                    {'name': 'Queens', 'lat': 40.7282, 'lon': -73.7949, 'pm25': base + np.random.randint(-10, 10)},
                    {'name': 'Bronx', 'lat': 40.8448, 'lon': -73.8648, 'pm25': base + np.random.randint(-10, 10)}
                ]
            }
            sensors = city_areas.get(city, [{'name': 'Center', 'lat': coords[0], 'lon': coords[1], 'pm25': base}])
        
        # Always try interpolation if we have sensors
        if len(sensors) >= 3:
            try:
                # Create DataFrame
                df = pd.DataFrame(sensors)
                
                # Get city bounds
                lat_margin = 0.15
                lon_margin = 0.15
                bounds = {
                    'min_lat': df['lat'].min() - lat_margin,
                    'max_lat': df['lat'].max() + lat_margin,
                    'min_lon': df['lon'].min() - lon_margin,
                    'max_lon': df['lon'].max() + lon_margin
                }
                
                # Interpolate
                interpolator = SpatialInterpolator()
                lat_range = (bounds['min_lat'], bounds['max_lat'])
                lon_range = (bounds['min_lon'], bounds['max_lon'])
                
                grid = interpolator.create_city_grid(lat_range, lon_range, resolution)
                predictions = interpolator.interpolate_idw(df[['lat', 'lon']], df['pm25'].values, grid, power=2)
                
                # Create heatmap points
                heatmap_points = []
                for i, (lat, lon) in enumerate(grid):
                    pm25 = float(predictions[i])
                    heatmap_points.append({
                        'lat': float(lat),
                        'lon': float(lon),
                        'pm25': pm25,
                        'intensity': min(pm25 / 200, 1.0)
                    })
                
                return {
                    'heatmap_points': heatmap_points,
                    'method': 'IDW',
                    'resolution': resolution,
                    'sensor_count': len(sensors),
                    'bounds': bounds
                }
            except Exception as e:
                print(f"Interpolation error: {e}")
                return {'heatmap_points': [], 'method': 'error', 'error': str(e)}
        
        return {'heatmap_points': [], 'method': 'insufficient_data', 'sensor_count': len(sensors)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/interpolate")
async def interpolate_location(city: str = "Delhi", lat: float = 28.6, lon: float = 77.2):
    """Estimate PM2.5 at specific location using spatial interpolation"""
    try:
        sensors = fetch_openaq(city)
        if not sensors or not SPATIAL_AVAILABLE:
            return {'estimated_pm25': None, 'method': 'unavailable'}
        
        df = pd.DataFrame(sensors)
        interpolator = SpatialInterpolator()
        
        estimated = interpolator.predict_at_location(lat, lon, df, n_nearest=5)
        
        # Calculate confidence
        distances = [np.sqrt((s['lat'] - lat)**2 + (s['lon'] - lon)**2) for s in sensors]
        nearest_dist = min(distances)
        confidence = max(0, 1 - (nearest_dist / 0.1))
        
        return {
            'estimated_pm25': round(estimated, 2),
            'confidence': round(confidence, 2),
            'method': 'IDW',
            'nearest_sensor_km': round(nearest_dist * 111, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
