"""
FastAPI Backend for AeroGuard Frontend with OpenAQ
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import requests

app = FastAPI(title="AeroGuard API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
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

def fetch_openaq(city: str):
    try:
        coords = CITY_COORDS.get(city)
        if not coords:
            print(f"No coords for {city}")
            return None
        
        url = "https://api.openaq.org/v2/latest"
        params = {
            'limit': 10,
            'parameter': 'pm25',
            'coordinates': f"{coords[0]},{coords[1]}",
            'radius': 50000,
        }
        
        print(f"Fetching OpenAQ for {city} at {coords}...")
        r = requests.get(url, params=params, timeout=10)
        print(f"Status: {r.status_code}")
        
        if r.status_code != 200:
            print(f"API failed with status {r.status_code}")
            return None
        
        data = r.json()
        results = data.get('results', [])
        print(f"Results found: {len(results)}")
        
        if not results:
            print("No results from OpenAQ, using mock data")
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
                print(f"  {sensor['name']}: {sensor['pm25']} at ({sensor['lat']}, {sensor['lon']})")
        
        return sensors if sensors else None
    except Exception as e:
        print(f"OpenAQ error: {e}")
        return None

@app.get("/api/forecast")
async def get_forecast(city: str = "Delhi", persona: str = "General Public"):
    try:
        # Try OpenAQ first
        sensors = fetch_openaq(city)
        
        # Fallback to mock data with real area names and realistic coordinates
        if not sensors:
            base = {'Delhi': 120, 'Mumbai': 85, 'Bangalore': 65, 'Chennai': 70, 'Kolkata': 95,
                   'Beijing': 110, 'Shanghai': 90, 'Los Angeles': 45, 'New York': 40, 'London': 35,
                   'Paris': 38, 'Tokyo': 42, 'Sydney': 30, 'Dubai': 75, 'Singapore': 55}.get(city, 80)
            
            coords = CITY_COORDS.get(city, (28.6, 77.2))
            
            # Realistic coordinates for specific areas within each city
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
                # Generic fallback for other cities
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
            
            print(f"Using mock data for {city} with {len(sensors)} sensors")
        
        current_pm25 = np.mean([s['pm25'] for s in sensors])
        
        forecast = [{'time': 'Now', 'pm25': current_pm25, 'forecast': None}]
        for i in range(6):
            forecast.append({'time': f'+{i+1}h', 'pm25': None, 'forecast': current_pm25 + np.random.uniform(-15, 15)})
        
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
            'forecast6h': float(forecast[-1]['forecast']),
            'aqi': aqi,
            'avg24h': float(current_pm25),
            'persona': persona,
            'threshold': threshold,
            'forecast': forecast,
            'sensors': sensors,
            'recommendations': recommendations
        }
    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
