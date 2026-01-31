"""
AeroGuard Configuration
API endpoints, mock data, and application settings.
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CACHE_DIR = BASE_DIR / "cache"
MODELS_DIR = BASE_DIR / "models"

# API Configuration
API_CONFIG = {
    'openweather_base': 'https://api.openweathermap.org/data/2.5',
    'aqicn_base': 'https://api.waqi.info',
    'api_key': os.getenv('OPENWEATHER_API_KEY', ''),
    'aqicn_token': os.getenv('AQICN_TOKEN', ''),
    'timeout': 10,
    'retry_attempts': 3
}

# Mock data for development
MOCK_DATA = {
    'cities': {
        'Delhi': {'base_aqi': 175, 'lat': 28.6139, 'lon': 77.2090},
        'Mumbai': {'base_aqi': 95, 'lat': 19.0760, 'lon': 72.8777},
        'Bangalore': {'base_aqi': 65, 'lat': 12.9716, 'lon': 77.5946},
        'Chennai': {'base_aqi': 78, 'lat': 13.0827, 'lon': 80.2707},
        'Kolkata': {'base_aqi': 142, 'lat': 22.5726, 'lon': 88.3639},
        'Hyderabad': {'base_aqi': 88, 'lat': 17.3850, 'lon': 78.4867},
        'Pune': {'base_aqi': 72, 'lat': 18.5204, 'lon': 73.8567},
        'Ahmedabad': {'base_aqi': 115, 'lat': 23.0225, 'lon': 72.5714},
        'Jaipur': {'base_aqi': 125, 'lat': 26.9124, 'lon': 75.7873},
        'Lucknow': {'base_aqi': 165, 'lat': 26.8467, 'lon': 80.9462}
    },
    'weather': {
        'temperature': 28.5,
        'humidity': 65,
        'wind_speed': 3.2,
        'pressure': 1013
    },
    'pollutants': {
        'pm25': {'unit': 'µg/m³', 'safe_limit': 35},
        'pm10': {'unit': 'µg/m³', 'safe_limit': 50},
        'o3': {'unit': 'ppb', 'safe_limit': 70},
        'no2': {'unit': 'ppb', 'safe_limit': 100},
        'so2': {'unit': 'ppb', 'safe_limit': 75},
        'co': {'unit': 'ppm', 'safe_limit': 9}
    }
}

# Model configuration
MODEL_CONFIG = {
    'default_model': 'xgboost',
    'sequence_length': 24,
    'forecast_horizon': 48,
    'train_test_split': 0.2,
    'random_state': 42
}

# Streamlit app configuration
APP_CONFIG = {
    'title': 'AeroGuard - Air Quality Forecasting',
    'page_icon': '🌬️',
    'layout': 'wide',
    'theme': {
        'primary_color': '#1E88E5',
        'background_color': '#0E1117',
        'secondary_background': '#262730',
        'text_color': '#FAFAFA'
    }
}

# AQI Categories
AQI_CATEGORIES = {
    'Good': {'range': (0, 50), 'color': '#00e400', 'description': 'Air quality is satisfactory'},
    'Moderate': {'range': (51, 100), 'color': '#ffff00', 'description': 'Acceptable air quality'},
    'Unhealthy for Sensitive Groups': {'range': (101, 150), 'color': '#ff7e00', 'description': 'Sensitive groups may be affected'},
    'Unhealthy': {'range': (151, 200), 'color': '#ff0000', 'description': 'Everyone may experience health effects'},
    'Very Unhealthy': {'range': (201, 300), 'color': '#8f3f97', 'description': 'Health alert for everyone'},
    'Hazardous': {'range': (301, 500), 'color': '#7e0023', 'description': 'Emergency conditions'}
}

def get_city_list():
    """Return list of available cities."""
    return list(MOCK_DATA['cities'].keys())

def get_city_coordinates(city: str):
    """Get coordinates for a city."""
    city_data = MOCK_DATA['cities'].get(city, {})
    return city_data.get('lat'), city_data.get('lon')
