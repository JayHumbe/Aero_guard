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

# Cities with coordinates
CITIES = {
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "country": "IN"},
    "Beijing": {"lat": 39.9042, "lon": 116.4074, "country": "CN"},
    "Los Angeles": {"lat": 34.0522, "lon": -118.2437, "country": "US"},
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
    
    # City-specific base values
    base_values = {
        "Delhi": 150,
        "Beijing": 85,
        "Los Angeles": 25,
        "London": 15
    }
    base = base_values.get(city, 50)
    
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
        "Beijing": 90,
        "Los Angeles": 28,
        "London": 18
    }
    base = base_values.get(city, 55)
    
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
    coords = CITIES.get(city, CITIES["Delhi"])
    lat, lon = coords["lat"], coords["lon"]
    
    # Generate 7 sensors around city center
    np.random.seed(42)  # Reproducible
    sensors = []
    station_names = ["Central", "North", "South", "East", "West", "Industrial", "Residential"]
    
    for i, name in enumerate(station_names):
        s_lat = lat + np.random.uniform(-0.1, 0.1)
        s_lon = lon + np.random.uniform(-0.1, 0.1)
        base_pm25 = 50 + np.random.uniform(-20, 80)
        
        sensors.append({
            'station': f"{city} {name}",
            'lat': s_lat,
            'lon': s_lon,
            'pm25': base_pm25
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
