"""
AeroGuard Configuration
Contains mock data for development and app constants.
"""

from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# =============================================================================
# APP CONSTANTS
# =============================================================================

APP_TITLE = "AeroGuard - AI Air Quality Forecaster"
APP_ICON = "🌍"

# Cities with coordinates (expanded with OpenAQ support)
CITIES = {
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "country": "IN"},
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "country": "IN"},
    "Bangalore": {"lat": 12.9716, "lon": 77.5946, "country": "IN"},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "country": "IN"},
    "Kolkata": {"lat": 22.5726, "lon": 88.3639, "country": "IN"},
    "Beijing": {"lat": 39.9042, "lon": 116.4074, "country": "CN"},
    "Shanghai": {"lat": 31.2304, "lon": 121.4737, "country": "CN"},
    "Los Angeles": {"lat": 34.0522, "lon": -118.2437, "country": "US"},
    "New York": {"lat": 40.7128, "lon": -74.0060, "country": "US"},
    "London": {"lat": 51.5074, "lon": -0.1278, "country": "GB"},
}

# Personas with thresholds
PERSONAS = {
    "👶👴 Children & Elderly": {
        "threshold": 12.0,
        "sensitivity": "high",
        "icon": "👶👴",
        "description": "Extra sensitive to air pollution"
    },
    "🏃💼 Athletes & Outdoor Workers": {
        "threshold": 35.0,
        "sensitivity": "medium",
        "icon": "🏃💼",
        "description": "Heavy breathing during outdoor activities"
    },
    "👥 General Public": {
        "threshold": 55.0,
        "sensitivity": "normal",
        "icon": "👥",
        "description": "Standard health guidelines"
    }
}

# AQI Color Scheme
AQI_LEVELS = {
    "Good": {"range": (0, 12), "color": "#00e400", "bg": "#e8f5e9"},
    "Moderate": {"range": (12, 35.4), "color": "#ffff00", "bg": "#fffde7"},
    "Sensitive": {"range": (35.4, 55.4), "color": "#ff7e00", "bg": "#fff3e0"},
    "Unhealthy": {"range": (55.4, 150.4), "color": "#ff0000", "bg": "#ffebee"},
    "Very Unhealthy": {"range": (150.4, 250.4), "color": "#8f3f97", "bg": "#f3e5f5"},
    "Hazardous": {"range": (250.4, 500), "color": "#7e0023", "bg": "#fce4ec"}
}

# =============================================================================
# MOCK DATA GENERATORS
# =============================================================================

def get_mock_historical(city: str, hours: int = 24) -> pd.DataFrame:
    """Generate mock historical PM2.5 data."""
    now = datetime.now()
    
    # City-specific base values (expanded for all cities)
    base_values = {
        "Delhi": 150,
        "Mumbai": 120,
        "Bangalore": 80,
        "Chennai": 90,
        "Kolkata": 130,
        "Beijing": 85,
        "Shanghai": 70,
        "Los Angeles": 25,
        "New York": 35,
        "London": 15
    }
    base = base_values.get(city, 50)  # Default for unknown cities
    
    timestamps = [now - timedelta(hours=i) for i in range(hours, 0, -1)]
    
    # Add diurnal pattern + noise
    values = []
    for i, ts in enumerate(timestamps):
        hour = ts.hour
        # Morning and evening peaks
        diurnal = 20 * np.sin((hour - 6) * np.pi / 12) if 6 <= hour <= 18 else -10
        noise = np.random.normal(0, 10)
        val = max(5, base + diurnal + noise)
        values.append(val)
    
    return pd.DataFrame({
        'timestamp': timestamps,
        'pm25': values
    })


def get_mock_forecast(city: str, hours: int = 6) -> pd.DataFrame:
    """Generate mock forecast data with confidence intervals."""
    now = datetime.now()
    
    base_values = {
        "Delhi": 160,
        "Mumbai": 130,
        "Bangalore": 85,
        "Chennai": 95,
        "Kolkata": 140,
        "Beijing": 90,
        "Shanghai": 75,
        "Los Angeles": 28,
        "New York": 38,
        "London": 18
    }
    base = base_values.get(city, 55)  # Default for unknown cities
    
    timestamps = [now + timedelta(hours=i) for i in range(1, hours + 1)]
    
    values = []
    lower_ci = []
    upper_ci = []
    
    for i in range(hours):
        trend = i * 3  # Slight upward trend
        noise = np.random.normal(0, 5)
        val = max(5, base + trend + noise)
        values.append(val)
        lower_ci.append(max(0, val - 15 - i * 2))
        upper_ci.append(val + 15 + i * 2)
    
    return pd.DataFrame({
        'timestamp': timestamps,
        'pm25': values,
        'lower_ci': lower_ci,
        'upper_ci': upper_ci
    })


def get_mock_sensors(city: str) -> pd.DataFrame:
    """Generate mock sensor locations for a city."""
    # Try to get coordinates from CITIES dict
    if city in CITIES:
        coords = CITIES[city]
        lat, lon = coords["lat"], coords["lon"]
    else:
        # For custom cities, generate random but consistent coordinates
        # Use city name as seed for reproducibility
        seed_value = sum(ord(c) for c in city)
        np.random.seed(seed_value)
        # Random location somewhere on Earth
        lat = np.random.uniform(-60, 70)  # Most populated areas
        lon = np.random.uniform(-180, 180)
    
    # Realistic localities for major cities (Names list)
    city_localities = {
        'Delhi': [
            "Connaught Place", "Dwarka Sector 10", "Anand Vihar", 
            "R.K. Puram", "Punjabi Bagh", "Okhla Phase 2", "Rohini"
        ],
        'Mumbai': [
            "Colaba", "Andheri East", "Bandra Kurla Complex", 
            "Borivali West", "Chembur", "Worli Sea Face", "Powai"
        ],
        'Bangalore': [
            "MG Road", "Whitefield", "Koramangala", "Indiranagar", 
            "Jayanagar", "Electronic City", "Hebbal"
        ],
        'Chennai': [
            "T. Nagar", "Adyar", "Velachery", "Anna Nagar", 
            "Mylapore", "Guindy", "Tambaram"
        ],
        'Kolkata': [
            "Park Street", "Salt Lake", "New Town", "Howrah Bridge", 
            "Ballygunge", "Dum Dum", "Alipore"
        ],
        'Beijing': ["Chaoyang", "Haidian", "Dongcheng", "Xicheng", "Fengtai", "Shijingshan", "Tongzhou"],
        'Shanghai': ["Pudong", "Huangpu", "Xuhui", "Jing'an", "Minhang", "Yangpu", "Hongkou"],
        'Los Angeles': ["Downtown", "Santa Monica", "Hollywood", "Pasadena", "Long Beach", "Beverly Hills", "Compton"],
        'New York': ["Manhattan", "Brooklyn Heights", "Queens", "Bronx Zoo", "Staten Island", "Central Park", "Harlem"],
        'London': ["Westminster", "Camden", "Greenwich", "Hackney", "Islington", "Kensington", "Lambeth"]
    }

    # Accurate coordinates for specific localities
    locality_coords = {
        # Delhi
        "Connaught Place": (28.6304, 77.2177),
        "Dwarka Sector 10": (28.5921, 77.0460),
        "Anand Vihar": (28.6469, 77.3160),
        "R.K. Puram": (28.5572, 77.1748),
        "Punjabi Bagh": (28.6617, 77.1342),
        "Okhla Phase 2": (28.5350, 77.2680),
        "Rohini": (28.7077, 77.1136),
        
        # Mumbai
        "Colaba": (18.9067, 72.8147),
        "Andheri East": (19.1136, 72.8697),
        "Bandra Kurla Complex": (19.0674, 72.8661),
        "Borivali West": (19.2310, 72.8427),
        "Chembur": (19.0522, 72.9005),
        "Worli Sea Face": (19.0178, 72.8151),
        "Powai": (19.1187, 72.9073),
        
        # Bangalore
        "MG Road": (12.9766, 77.5993),
        "Whitefield": (12.9698, 77.7500),
        "Koramangala": (12.9352, 77.6245),
        "Indiranagar": (12.9719, 77.6412),
        "Jayanagar": (12.9250, 77.5938),
        "Electronic City": (12.8399, 77.6770),
        "Hebbal": (13.0354, 77.5988),
        
        # Chennai
        "T. Nagar": (13.0418, 80.2341),
        "Adyar": (13.0012, 80.2565),
        "Velachery": (12.9815, 80.2180),
        "Anna Nagar": (13.0850, 80.2101),
        "Mylapore": (13.0368, 80.2676),
        "Guindy": (13.0067, 80.2206),
        "Tambaram": (12.9249, 80.1469),
        
        # Kolkata
        "Park Street": (22.5555, 88.3524),
        "Salt Lake": (22.5867, 88.4173),
        "New Town": (22.5629, 88.4605),
        "Howrah Bridge": (22.5851, 88.3468),
        "Ballygunge": (22.5280, 88.3659),
        "Dum Dum": (22.6420, 88.4312),
        "Alipore": (22.5323, 88.3323),

        # Global Cities (Approximate Centers)
        "Manhattan": (40.7831, -73.9712),
        "Brooklyn Heights": (40.6960, -73.9933),
        "Central Park": (40.7829, -73.9654),
        "Westminster": (51.4975, -0.1357),
        "Camden": (51.5290, -0.1426),
        "Pudong": (31.2200, 121.5440),
        "Chaoyang": (39.9042, 116.4074)
    }

    # Generate sensors
    np.random.seed(42)  # Reproducible
    sensors = []
    
    # Get specific localities or fallback to generic
    station_names = city_localities.get(city, ["Central", "North", "South", "East", "West", "Industrial", "Residential"])
    
    for i, name in enumerate(station_names):
        # Check if we have exact coords, otherwise use random offset
        if name in locality_coords:
            s_lat, s_lon = locality_coords[name]
        else:
            s_lat = lat + np.random.uniform(-0.08, 0.08)
            s_lon = lon + np.random.uniform(-0.08, 0.08)
            
        base_pm25 = 50 + np.random.uniform(-20, 80)
        
        # Add some variance based on location type naming
        if "Industrial" in name or "Okhla" in name or "Chembur" in name:
            base_pm25 += 40
        elif "Park" in name or "Green" in name or "Residential" in name:
            base_pm25 -= 20
            
        sensors.append({
            'station': name, # Use just the name
            'name': name,    
            'lat': s_lat,
            'lon': s_lon,
            'pm25': max(10, base_pm25)
        })
    
    return pd.DataFrame(sensors)


def get_mock_recommendations(persona: str, current_pm25: float) -> list:
    """Get personalized recommendations based on persona and AQI."""
    
    base_recs = []
    
    threshold = PERSONAS.get(persona, PERSONAS["👥 General Public"])["threshold"]
    
    if current_pm25 > threshold * 2:
        # High risk
        base_recs = [
            "🚫 **Avoid all outdoor activities**",
            "😷 Use N95 mask if going outside is essential",
            "🏠 Keep windows and doors closed",
            "💨 Run air purifier on high setting",
            "👨‍⚕️ Consult doctor if experiencing symptoms"
        ]
    elif current_pm25 > threshold:
        # Moderate risk
        base_recs = [
            "⏰ Limit outdoor activities to early morning",
            "😷 Consider wearing a mask outdoors",
            "🏃 Move exercise indoors today",
            "💧 Stay hydrated to help your respiratory system"
        ]
    else:
        # Low risk
        base_recs = [
            "✅ Air quality is within your safe range",
            "🌳 Good time for outdoor activities",
            "🪟 Consider opening windows for fresh air"
        ]
    
    return base_recs[:3]


def get_aqi_level(pm25: float) -> tuple:
    """Get AQI level name and color for a PM2.5 value."""
    for level, data in AQI_LEVELS.items():
        if data["range"][0] <= pm25 < data["range"][1]:
            return level, data["color"], data["bg"]
    return "Hazardous", AQI_LEVELS["Hazardous"]["color"], AQI_LEVELS["Hazardous"]["bg"]


def get_mock_explanation(city: str, forecast_trend: str) -> str:
    """Generate AI explanation text."""
    explanations = {
        "rising": f"""
**📈 Forecast Analysis for {city}**

The AI model predicts **rising pollution levels** over the next 6 hours. Key contributing factors:

- 🚗 **Traffic Patterns**: Rush hour congestion expected
- 🏭 **Industrial Activity**: Peak production hours
- 🌡️ **Weather**: Low wind speeds limiting dispersion

*Confidence: 85% based on 30-day pattern analysis*
        """,
        "stable": f"""
**➡️ Forecast Analysis for {city}**

Pollution levels are expected to remain **relatively stable**. Contributing factors:

- 🌬️ **Weather**: Moderate wind aiding dispersion
- 📅 **Day Type**: Typical weekday patterns
- 🌡️ **Temperature**: Normal seasonal range

*Confidence: 78% based on historical patterns*
        """,
        "falling": f"""
**📉 Forecast Analysis for {city}**

Good news! The model predicts **improving air quality**. Key factors:

- 🌬️ **Weather**: Strong winds forecasted
- 🌧️ **Precipitation**: Light rain expected (clears particulates)
- 📉 **Emissions**: Lower activity period

*Confidence: 82% based on weather forecast integration*
        """
    }
    return explanations.get(forecast_trend, explanations["stable"])
