"""
Spatial Analysis Module for AeroGuard
Geographic visualization and spatial interpolation of air quality data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import folium
from folium.plugins import HeatMap
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpatialAnalyzer:
    """Spatial analysis and visualization for air quality data."""
    
    AQI_COLORS = {
        'Good': '#00e400',
        'Moderate': '#ffff00',
        'Unhealthy for Sensitive Groups': '#ff7e00',
        'Unhealthy': '#ff0000',
        'Very Unhealthy': '#8f3f97',
        'Hazardous': '#7e0023'
    }
    
    def __init__(self, default_location: Tuple[float, float] = (28.6139, 77.2090)):
        self.default_location = default_location
        self.geocoder = Nominatim(user_agent="aeroguard")
        self.location_cache = {}
        
    def geocode_city(self, city_name: str) -> Optional[Tuple[float, float]]:
        """Get coordinates for a city name."""
        if city_name in self.location_cache:
            return self.location_cache[city_name]
        try:
            location = self.geocoder.geocode(city_name)
            if location:
                coords = (location.latitude, location.longitude)
                self.location_cache[city_name] = coords
                return coords
        except Exception as e:
            logger.warning(f"Geocoding failed for {city_name}: {e}")
        return None
    
    def get_aqi_category(self, aqi: int) -> str:
        """Get AQI category from value."""
        if aqi <= 50: return "Good"
        elif aqi <= 100: return "Moderate"
        elif aqi <= 150: return "Unhealthy for Sensitive Groups"
        elif aqi <= 200: return "Unhealthy"
        elif aqi <= 300: return "Very Unhealthy"
        else: return "Hazardous"
    
    def get_aqi_color(self, aqi: int) -> str:
        """Get color for AQI value."""
        return self.AQI_COLORS.get(self.get_aqi_category(aqi), '#808080')
    
    def create_base_map(self, center: Optional[Tuple[float, float]] = None, zoom: int = 10) -> folium.Map:
        """Create a base folium map."""
        center = center or self.default_location
        return folium.Map(location=center, zoom_start=zoom, tiles='cartodbpositron')
    
    def create_aqi_map(self, data: List[Dict], center: Optional[Tuple[float, float]] = None) -> folium.Map:
        """Create a map with AQI markers for multiple locations."""
        if not data:
            return self.create_base_map(center)
        
        if center is None:
            lats = [d['lat'] for d in data if 'lat' in d]
            lons = [d['lon'] for d in data if 'lon' in d]
            center = (np.mean(lats), np.mean(lons)) if lats else self.default_location
        
        m = self.create_base_map(center)
        
        for point in data:
            if 'lat' not in point or 'lon' not in point:
                continue
            aqi = point.get('aqi', 0)
            city = point.get('city', 'Unknown')
            color = self.get_aqi_color(aqi)
            
            folium.CircleMarker(
                location=[point['lat'], point['lon']],
                radius=15,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.7,
                tooltip=f"{city}: AQI {aqi}"
            ).add_to(m)
        
        return m
    
    def create_heatmap(self, data: List[Dict], center: Optional[Tuple[float, float]] = None) -> folium.Map:
        """Create a heatmap of AQI values."""
        m = self.create_base_map(center)
        heat_data = [[p['lat'], p['lon'], min(p['aqi'] / 300, 1.0)] 
                     for p in data if 'lat' in p and 'lon' in p and 'aqi' in p]
        if heat_data:
            HeatMap(heat_data, radius=25, blur=15).add_to(m)
        return m
    
    def calculate_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Calculate distance between two points in kilometers."""
        return geodesic(point1, point2).kilometers
    
    def find_nearest_stations(self, location: Tuple[float, float], stations: List[Dict], n: int = 5) -> List[Dict]:
        """Find nearest monitoring stations to a location."""
        for station in stations:
            station['distance'] = self.calculate_distance(location, (station['lat'], station['lon']))
        return sorted(stations, key=lambda x: x['distance'])[:n]


if __name__ == "__main__":
    analyzer = SpatialAnalyzer()
    sample_data = [
        {'city': 'Delhi', 'lat': 28.6139, 'lon': 77.2090, 'aqi': 185},
        {'city': 'Mumbai', 'lat': 19.0760, 'lon': 72.8777, 'aqi': 95},
        {'city': 'Bangalore', 'lat': 12.9716, 'lon': 77.5946, 'aqi': 65},
    ]
    aqi_map = analyzer.create_aqi_map(sample_data)
    print("Spatial analyzer ready!")
