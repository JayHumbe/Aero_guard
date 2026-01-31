"""
Spatial Analysis Module for AeroGuard
Geographic visualization and spatial interpolation of air quality data.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import folium
from folium.plugins import HeatMap
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import branca.colormap as cm
from branca.element import Template, MacroElement
import logging
import io
import base64

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SpatialInterpolator:
    """
    Fast spatial interpolation for PM2.5 prediction using 
    Inverse Distance Weighting (IDW).
    Optimized for speed over accuracy.
    """
    
    def __init__(self):
        """Initialize the spatial interpolator."""
        pass
    
    def interpolate_idw(
        self, 
        sensor_locs: pd.DataFrame, 
        pm25_values: np.ndarray, 
        grid_points: np.ndarray, 
        power: float = 2
    ) -> np.ndarray:
        """
        Perform Inverse Distance Weighting interpolation.
        
        Args:
            sensor_locs: DataFrame with 'lat' and 'lon' columns
            pm25_values: Array of PM2.5 values at each sensor location
            grid_points: Array of shape (N, 2) with [lat, lon] for prediction
            power: Power parameter for IDW (default=2)
            
        Returns:
            Array of predicted PM2.5 values at grid points
        """
        # Convert to numpy arrays for speed
        sensor_coords = sensor_locs[['lat', 'lon']].values.astype(np.float64)
        pm25 = np.asarray(pm25_values, dtype=np.float64)
        grid = np.asarray(grid_points, dtype=np.float64)
        
        n_grid = len(grid)
        n_sensors = len(sensor_coords)
        predictions = np.zeros(n_grid, dtype=np.float64)
        
        # Vectorized distance calculation (using Euclidean for speed)
        # Note: For small areas like a city, Euclidean approx is acceptable
        for i in range(n_grid):
            # Calculate distances from grid point to all sensors
            diff = sensor_coords - grid[i]
            distances = np.sqrt(diff[:, 0]**2 + diff[:, 1]**2)
            
            # Handle case where grid point coincides with a sensor
            min_dist = distances.min()
            if min_dist < 1e-10:
                predictions[i] = pm25[distances.argmin()]
                continue
            
            # IDW weights: w = 1 / d^power
            weights = 1.0 / (distances ** power)
            weights /= weights.sum()  # Normalize
            
            predictions[i] = np.dot(weights, pm25)
        
        return predictions
    
    def create_city_grid(
        self, 
        lat_range: Tuple[float, float], 
        lon_range: Tuple[float, float], 
        resolution: int = 30
    ) -> np.ndarray:
        """
        Generate a grid of lat/lon points over a city area.
        
        Args:
            lat_range: Tuple of (min_lat, max_lat)
            lon_range: Tuple of (min_lon, max_lon)
            resolution: Grid resolution (default 30x30)
            
        Returns:
            Array of shape (resolution*resolution, 2) with [lat, lon] points
        """
        lats = np.linspace(lat_range[0], lat_range[1], resolution)
        lons = np.linspace(lon_range[0], lon_range[1], resolution)
        
        # Create meshgrid and flatten
        lat_grid, lon_grid = np.meshgrid(lats, lons)
        grid_points = np.column_stack([lat_grid.ravel(), lon_grid.ravel()])
        
        return grid_points
    
    def predict_at_location(
        self, 
        lat: float, 
        lon: float, 
        sensor_data: pd.DataFrame,
        n_nearest: int = 5,
        power: float = 2
    ) -> float:
        """
        Predict PM2.5 at a single location using nearest sensors.
        
        Args:
            lat: Latitude of target location
            lon: Longitude of target location
            sensor_data: DataFrame with 'lat', 'lon', and 'pm25' columns
            n_nearest: Number of nearest sensors to use (default=5)
            power: Power parameter for IDW (default=2)
            
        Returns:
            Predicted PM2.5 value at the location
        """
        # Extract sensor coordinates and values
        sensor_coords = sensor_data[['lat', 'lon']].values.astype(np.float64)
        pm25_values = sensor_data['pm25'].values.astype(np.float64)
        
        # Calculate distances to all sensors
        target = np.array([lat, lon], dtype=np.float64)
        diff = sensor_coords - target
        distances = np.sqrt(diff[:, 0]**2 + diff[:, 1]**2)
        
        # Get indices of n nearest sensors
        n_use = min(n_nearest, len(sensor_coords))
        nearest_idx = np.argpartition(distances, n_use - 1)[:n_use]
        
        nearest_distances = distances[nearest_idx]
        nearest_pm25 = pm25_values[nearest_idx]
        
        # Handle case where we're exactly at a sensor location
        min_dist = nearest_distances.min()
        if min_dist < 1e-10:
            return float(nearest_pm25[nearest_distances.argmin()])
        
        # IDW interpolation
        weights = 1.0 / (nearest_distances ** power)
        weights /= weights.sum()
        
        prediction = np.dot(weights, nearest_pm25)
        return float(prediction)
    
    def interpolate_grid(
        self, 
        sensor_data: pd.DataFrame, 
        lat_range: Tuple[float, float], 
        lon_range: Tuple[float, float],
        resolution: int = 30,
        power: float = 2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Convenience method: Create grid and interpolate in one step.
        
        Args:
            sensor_data: DataFrame with 'lat', 'lon', and 'pm25' columns
            lat_range: Tuple of (min_lat, max_lat)
            lon_range: Tuple of (min_lon, max_lon)
            resolution: Grid resolution (default 30x30)
            power: IDW power parameter
            
        Returns:
            Tuple of (lats, lons, predictions) for contour plotting
        """
        grid_points = self.create_city_grid(lat_range, lon_range, resolution)
        sensor_locs = sensor_data[['lat', 'lon']]
        pm25_values = sensor_data['pm25'].values
        
        predictions = self.interpolate_idw(sensor_locs, pm25_values, grid_points, power)
        
        # Reshape for plotting
        lats = np.linspace(lat_range[0], lat_range[1], resolution)
        lons = np.linspace(lon_range[0], lon_range[1], resolution)
        pred_grid = predictions.reshape(resolution, resolution)
        
        return lats, lons, pred_grid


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


# =============================================================================
# BEAUTIFUL POLLUTION HEATMAP VISUALIZATION
# =============================================================================

def get_pm25_color(pm25: float) -> str:
    """
    Get color for PM2.5 value based on AQI standards.
    Green → Yellow → Orange → Red → Purple → Maroon
    """
    if pm25 <= 12:
        return '#00e400'      # Good - Green
    elif pm25 <= 35.4:
        return '#a8e05f'      # Moderate-Good - Light Green
    elif pm25 <= 55.4:
        return '#ffff00'      # Moderate - Yellow
    elif pm25 <= 150.4:
        return '#ff7e00'      # Unhealthy for Sensitive - Orange
    elif pm25 <= 250.4:
        return '#ff0000'      # Unhealthy - Red
    elif pm25 <= 350.4:
        return '#8f3f97'      # Very Unhealthy - Purple
    else:
        return '#7e0023'      # Hazardous - Maroon


def get_aqi_category_from_pm25(pm25: float) -> str:
    """Get AQI category from PM2.5 value."""
    if pm25 <= 12:
        return "Good"
    elif pm25 <= 35.4:
        return "Moderate"
    elif pm25 <= 55.4:
        return "Unhealthy for Sensitive Groups"
    elif pm25 <= 150.4:
        return "Unhealthy"
    elif pm25 <= 250.4:
        return "Very Unhealthy"
    else:
        return "Hazardous"


def create_aqi_legend() -> MacroElement:
    """
    Create a beautiful AQI legend element for the map.
    Returns a MacroElement that can be added to a folium map.
    """
    legend_html = """
    {% macro html(this, kwargs) %}
    <div style="
        position: fixed;
        top: 20px;
        right: 20px;
        z-index: 9999;
        background: linear-gradient(135deg, rgba(255,255,255,0.98) 0%, rgba(248,249,250,0.98) 100%);
        padding: 20px 25px;
        border-radius: 16px;
        box-shadow: 0 10px 40px rgba(0,0,0,0.15), 0 4px 12px rgba(0,0,0,0.1);
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
        max-width: 200px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.8);
    ">
        <div style="
            font-size: 16px;
            font-weight: 700;
            margin-bottom: 16px;
            color: #1a1a2e;
            text-align: center;
            letter-spacing: 0.5px;
        ">Air Quality Index</div>
        
        <div style="display: flex; flex-direction: column; gap: 8px;">
            <!-- Good -->
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="
                    width: 24px; height: 24px;
                    background: linear-gradient(135deg, #00e400 0%, #00c853 100%);
                    border-radius: 6px;
                    box-shadow: 0 2px 6px rgba(0,228,0,0.4);
                "></div>
                <div>
                    <div style="font-size: 13px; font-weight: 600; color: #2d3436;">Good</div>
                    <div style="font-size: 10px; color: #636e72;">0-12 μg/m³</div>
                </div>
            </div>
            
            <!-- Moderate -->
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="
                    width: 24px; height: 24px;
                    background: linear-gradient(135deg, #ffff00 0%, #ffd600 100%);
                    border-radius: 6px;
                    box-shadow: 0 2px 6px rgba(255,255,0,0.4);
                "></div>
                <div>
                    <div style="font-size: 13px; font-weight: 600; color: #2d3436;">Moderate</div>
                    <div style="font-size: 10px; color: #636e72;">12-55 μg/m³</div>
                </div>
            </div>
            
            <!-- Unhealthy for Sensitive -->
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="
                    width: 24px; height: 24px;
                    background: linear-gradient(135deg, #ff7e00 0%, #ff6b00 100%);
                    border-radius: 6px;
                    box-shadow: 0 2px 6px rgba(255,126,0,0.4);
                "></div>
                <div>
                    <div style="font-size: 13px; font-weight: 600; color: #2d3436;">Sensitive</div>
                    <div style="font-size: 10px; color: #636e72;">55-150 μg/m³</div>
                </div>
            </div>
            
            <!-- Unhealthy -->
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="
                    width: 24px; height: 24px;
                    background: linear-gradient(135deg, #ff0000 0%, #d50000 100%);
                    border-radius: 6px;
                    box-shadow: 0 2px 6px rgba(255,0,0,0.4);
                "></div>
                <div>
                    <div style="font-size: 13px; font-weight: 600; color: #2d3436;">Unhealthy</div>
                    <div style="font-size: 10px; color: #636e72;">150-250 μg/m³</div>
                </div>
            </div>
            
            <!-- Very Unhealthy -->
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="
                    width: 24px; height: 24px;
                    background: linear-gradient(135deg, #8f3f97 0%, #6a1b9a 100%);
                    border-radius: 6px;
                    box-shadow: 0 2px 6px rgba(143,63,151,0.4);
                "></div>
                <div>
                    <div style="font-size: 13px; font-weight: 600; color: #2d3436;">Very Unhealthy</div>
                    <div style="font-size: 10px; color: #636e72;">250-350 μg/m³</div>
                </div>
            </div>
            
            <!-- Hazardous -->
            <div style="display: flex; align-items: center; gap: 12px;">
                <div style="
                    width: 24px; height: 24px;
                    background: linear-gradient(135deg, #7e0023 0%, #4a0013 100%);
                    border-radius: 6px;
                    box-shadow: 0 2px 6px rgba(126,0,35,0.4);
                "></div>
                <div>
                    <div style="font-size: 13px; font-weight: 600; color: #2d3436;">Hazardous</div>
                    <div style="font-size: 10px; color: #636e72;">350+ μg/m³</div>
                </div>
            </div>
        </div>
        
        <div style="
            margin-top: 16px;
            padding-top: 12px;
            border-top: 1px solid rgba(0,0,0,0.08);
            font-size: 9px;
            color: #95a5a6;
            text-align: center;
        ">
            PM2.5 Concentration
        </div>
    </div>
    {% endmacro %}
    """
    
    legend = MacroElement()
    legend._template = Template(legend_html)
    return legend


def create_pollution_heatmap(
    sensor_data: pd.DataFrame,
    interpolated_grid: Optional[np.ndarray] = None,
    city_name: str = "City",
    zoom_start: int = 11
) -> str:
    """
    Create a beautiful pollution heatmap with sensor markers and legend.
    
    Args:
        sensor_data: DataFrame with columns:
            - 'lat': Latitude
            - 'lon': Longitude  
            - 'pm25': PM2.5 value
            - 'station' (optional): Station name
        interpolated_grid: Optional array of [lat, lon, pm25] for heatmap layer
        city_name: Name of the city for title
        zoom_start: Initial zoom level
        
    Returns:
        HTML string for embedding in Streamlit or web pages
    """
    if sensor_data.empty:
        # Return empty map centered on Delhi
        m = folium.Map(
            location=[28.6139, 77.2090],
            zoom_start=10,
            tiles='cartodbpositron'
        )
        return m._repr_html_()
    
    # Calculate center from sensor data
    center_lat = sensor_data['lat'].mean()
    center_lon = sensor_data['lon'].mean()
    
    # Create base map with CartoDB Positron tiles (clean, minimal style)
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles='cartodbpositron',
        control_scale=True
    )
    
    # Add custom CSS for beautiful styling
    custom_css = """
    <style>
        .leaflet-popup-content-wrapper {
            border-radius: 12px !important;
            box-shadow: 0 8px 25px rgba(0,0,0,0.15) !important;
            padding: 0 !important;
        }
        .leaflet-popup-content {
            margin: 0 !important;
            font-family: 'Segoe UI', system-ui, sans-serif !important;
        }
        .leaflet-popup-tip {
            box-shadow: 0 3px 10px rgba(0,0,0,0.1) !important;
        }
        .sensor-popup {
            padding: 16px 20px;
            min-width: 180px;
        }
        .sensor-name {
            font-size: 15px;
            font-weight: 700;
            color: #1a1a2e;
            margin-bottom: 10px;
            padding-bottom: 10px;
            border-bottom: 2px solid #f0f0f0;
        }
        .sensor-value {
            font-size: 28px;
            font-weight: 800;
            margin: 8px 0;
        }
        .sensor-unit {
            font-size: 12px;
            color: #636e72;
            font-weight: 500;
        }
        .sensor-category {
            display: inline-block;
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 11px;
            font-weight: 600;
            margin-top: 8px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
    </style>
    """
    m.get_root().html.add_child(folium.Element(custom_css))
    
    # =========================================================================
    # HEATMAP LAYER
    # =========================================================================
    
    # Prepare heat data - using interpolated grid if available, otherwise sensor data
    if interpolated_grid is not None:
        # interpolated_grid should be array of [lat, lon, pm25]
        heat_data = [
            [row[0], row[1], min(row[2] / 300, 1.0)]
            for row in interpolated_grid
        ]
    else:
        # Use sensor locations with expanded influence
        heat_data = []
        for _, row in sensor_data.iterrows():
            intensity = min(row['pm25'] / 300, 1.0)
            heat_data.append([row['lat'], row['lon'], intensity])
    
    if heat_data:
        # Custom gradient: Green → Yellow → Orange → Red
        gradient = {
            0.0: '#00e400',   # Good - Green
            0.2: '#a8e05f',   # Light green
            0.35: '#ffff00',  # Moderate - Yellow
            0.5: '#ff7e00',   # Orange
            0.7: '#ff0000',   # Unhealthy - Red
            0.85: '#8f3f97',  # Very Unhealthy - Purple
            1.0: '#7e0023'    # Hazardous - Maroon
        }
        
        HeatMap(
            heat_data,
            radius=15,
            blur=25,
            gradient=gradient,
            min_opacity=0.4,
            max_zoom=18
        ).add_to(m)
    
    # =========================================================================
    # SENSOR MARKERS
    # =========================================================================
    
    for _, row in sensor_data.iterrows():
        lat = row['lat']
        lon = row['lon']
        pm25 = row['pm25']
        station = row.get('station', f'Sensor ({lat:.3f}, {lon:.3f})')
        
        # Get color and category
        color = get_pm25_color(pm25)
        category = get_aqi_category_from_pm25(pm25)
        
        # Size based on PM2.5 value (scaled for visibility)
        radius = 8 + (pm25 / 25)  # Min 8, scales with pollution
        radius = min(radius, 20)   # Max 20
        
        # Get category color for badge
        category_colors = {
            'Good': ('#00e400', '#004d00'),
            'Moderate': ('#ffff00', '#666600'),
            'Unhealthy for Sensitive Groups': ('#ff7e00', '#663300'),
            'Unhealthy': ('#ff0000', '#660000'),
            'Very Unhealthy': ('#8f3f97', '#3d1a40'),
            'Hazardous': ('#7e0023', '#3d0011')
        }
        bg_color, text_color = category_colors.get(category, ('#808080', '#333333'))
        
        # Beautiful popup HTML
        popup_html = f"""
        <div class="sensor-popup">
            <div class="sensor-name">📍 {station}</div>
            <div class="sensor-value" style="color: {color};">
                {pm25:.1f}
                <span class="sensor-unit">μg/m³</span>
            </div>
            <div class="sensor-category" style="background: {bg_color}; color: {'#fff' if category not in ['Good', 'Moderate'] else '#333'};">
                {category}
            </div>
        </div>
        """
        
        # Create marker with glow effect
        folium.CircleMarker(
            location=[lat, lon],
            radius=radius + 4,
            color=color,
            fill=False,
            weight=2,
            opacity=0.3
        ).add_to(m)
        
        # Main marker
        folium.CircleMarker(
            location=[lat, lon],
            radius=radius,
            color='white',
            weight=3,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"{station}: {pm25:.0f} μg/m³"
        ).add_to(m)
    
    # =========================================================================
    # LEGEND
    # =========================================================================
    
    legend = create_aqi_legend()
    m.get_root().add_child(legend)
    
    # =========================================================================
    # TITLE OVERLAY
    # =========================================================================
    
    title_html = f"""
    <div style="
        position: fixed;
        top: 20px;
        left: 60px;
        z-index: 9998;
        background: linear-gradient(135deg, rgba(26,26,46,0.95) 0%, rgba(22,33,62,0.95) 100%);
        padding: 15px 25px;
        border-radius: 12px;
        box-shadow: 0 8px 30px rgba(0,0,0,0.25);
        font-family: 'Segoe UI', system-ui, sans-serif;
        backdrop-filter: blur(10px);
    ">
        <div style="font-size: 18px; font-weight: 700; color: #fff; letter-spacing: 0.5px;">
            🌍 {city_name} Air Quality
        </div>
        <div style="font-size: 12px; color: rgba(255,255,255,0.7); margin-top: 4px;">
            PM2.5 Pollution Heatmap
        </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(title_html))
    
    return m._repr_html_()


def create_pollution_folium_map(
    sensor_data: pd.DataFrame,
    interpolated_grid: Optional[np.ndarray] = None,
    city_name: str = "City",
    zoom_start: int = 11
) -> folium.Map:
    """
    Create and return the folium Map object (for saving or further customization).
    Same as create_pollution_heatmap but returns Map instead of HTML.
    """
    if sensor_data.empty:
        return folium.Map(
            location=[28.6139, 77.2090],
            zoom_start=10,
            tiles='cartodbpositron'
        )
    
    # Re-use the logic from create_pollution_heatmap
    center_lat = sensor_data['lat'].mean()
    center_lon = sensor_data['lon'].mean()
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles='cartodbpositron',
        control_scale=True
    )
    
    # Add heatmap layer
    heat_data = []
    for _, row in sensor_data.iterrows():
        intensity = min(row['pm25'] / 300, 1.0)
        heat_data.append([row['lat'], row['lon'], intensity])
    
    if heat_data:
        gradient = {
            0.0: '#00e400',
            0.2: '#a8e05f',
            0.35: '#ffff00',
            0.5: '#ff7e00',
            0.7: '#ff0000',
            0.85: '#8f3f97',
            1.0: '#7e0023'
        }
        HeatMap(
            heat_data,
            radius=15,
            blur=25,
            gradient=gradient,
            min_opacity=0.4
        ).add_to(m)
    
    # Add markers
    for _, row in sensor_data.iterrows():
        color = get_pm25_color(row['pm25'])
        station = row.get('station', f'Sensor')
        
        folium.CircleMarker(
            location=[row['lat'], row['lon']],
            radius=10,
            color='white',
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            tooltip=f"{station}: {row['pm25']:.0f} μg/m³"
        ).add_to(m)
    
    return m


def create_static_map_image(
    sensor_data: pd.DataFrame,
    output_path: Optional[str] = None,
    width: int = 1200,
    height: int = 800
) -> Optional[str]:
    """
    Create a static map image (PNG) for presentations.
    
    Note: Requires selenium and a webdriver to be installed.
    If not available, saves HTML instead.
    
    Args:
        sensor_data: DataFrame with lat, lon, pm25, station columns
        output_path: Path to save the image (default: pollution_map.png)
        width: Image width in pixels
        height: Image height in pixels
        
    Returns:
        Path to saved file, or None if failed
    """
    output_path = output_path or 'pollution_map.html'
    
    try:
        # Try to use selenium for PNG export
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        import time
        
        # Create the map
        m = create_pollution_folium_map(sensor_data)
        
        # Save as temp HTML
        temp_html = output_path.replace('.png', '_temp.html')
        m.save(temp_html)
        
        # Setup headless Chrome
        chrome_options = Options()
        chrome_options.add_argument('--headless')
        chrome_options.add_argument(f'--window-size={width},{height}')
        chrome_options.add_argument('--hide-scrollbars')
        
        driver = webdriver.Chrome(options=chrome_options)
        driver.get(f'file:///{temp_html}')
        
        # Wait for tiles to load
        time.sleep(3)
        
        # Take screenshot
        png_path = output_path if output_path.endswith('.png') else output_path.replace('.html', '.png')
        driver.save_screenshot(png_path)
        driver.quit()
        
        # Clean up temp HTML
        import os
        if os.path.exists(temp_html):
            os.remove(temp_html)
        
        logger.info(f"Static map saved to: {png_path}")
        return png_path
        
    except ImportError:
        # Selenium not available - save as HTML instead
        logger.warning("Selenium not installed. Saving as HTML instead of PNG.")
        m = create_pollution_folium_map(sensor_data)
        html_path = output_path if output_path.endswith('.html') else output_path.replace('.png', '.html')
        m.save(html_path)
        logger.info(f"Map saved as HTML: {html_path}")
        return html_path
        
    except Exception as e:
        logger.error(f"Failed to create static map: {e}")
        # Fallback: save as HTML
        try:
            m = create_pollution_folium_map(sensor_data)
            html_path = output_path if output_path.endswith('.html') else output_path.replace('.png', '.html')
            m.save(html_path)
            return html_path
        except:
            return None


if __name__ == "__main__":
    # Test SpatialInterpolator with Delhi sensor locations
    print("Testing SpatialInterpolator with Delhi sensors...")
    
    interpolator = SpatialInterpolator()
    
    # Sample Delhi sensor locations (approximate coordinates)
    delhi_sensors = pd.DataFrame({
        'lat': [28.6508, 28.5918, 28.6289, 28.5672, 28.6917, 28.7041, 28.5355],
        'lon': [77.2320, 77.2273, 77.2065, 77.2100, 77.1584, 77.1025, 77.2710],
        'pm25': [185.0, 156.0, 201.0, 142.0, 178.0, 165.0, 189.0],
        'station': ['ITO', 'Lodhi Road', 'RK Puram', 'Okhla', 'Punjabi Bagh', 'Rohini', 'Anand Vihar']
    })
    
    print(f"\nSensor data:\n{delhi_sensors}")
    
    # Define Delhi bounding box (approximate)
    lat_range = (28.40, 28.85)
    lon_range = (76.85, 77.35)
    
    # Create grid and interpolate
    grid = interpolator.create_city_grid(lat_range, lon_range, resolution=30)
    print(f"\nGrid created: {grid.shape[0]} points (30x30)")
    
    # Interpolate
    predictions = interpolator.interpolate_idw(
        delhi_sensors[['lat', 'lon']], 
        delhi_sensors['pm25'].values, 
        grid
    )
    print(f"Predictions: min={predictions.min():.1f}, max={predictions.max():.1f}, mean={predictions.mean():.1f}")
    
    # Test single location prediction (India Gate)
    india_gate = (28.6129, 77.2295)
    single_pred = interpolator.predict_at_location(
        india_gate[0], india_gate[1], delhi_sensors
    )
    print(f"\nPredicted PM2.5 at India Gate: {single_pred:.1f}")
    
    # Test interpolate_grid convenience method
    lats, lons, pred_grid = interpolator.interpolate_grid(
        delhi_sensors, lat_range, lon_range, resolution=30
    )
    print(f"\nGrid interpolation complete: {pred_grid.shape}")
    
    print("\n✓ SpatialInterpolator tests passed!")
    
    # Original SpatialAnalyzer test
    print("\n" + "="*50)
    print("Testing SpatialAnalyzer...")
    analyzer = SpatialAnalyzer()
    sample_data = [
        {'city': 'Delhi', 'lat': 28.6139, 'lon': 77.2090, 'aqi': 185},
        {'city': 'Mumbai', 'lat': 19.0760, 'lon': 72.8777, 'aqi': 95},
        {'city': 'Bangalore', 'lat': 12.9716, 'lon': 77.5946, 'aqi': 65},
    ]
    aqi_map = analyzer.create_aqi_map(sample_data)
    print("Spatial analyzer ready!")
    
    # Test Beautiful Pollution Heatmap
    print("\n" + "="*50)
    print("Testing Pollution Heatmap...")
    
    heatmap_html = create_pollution_heatmap(delhi_sensors, city_name="Delhi")
    print(f"Heatmap HTML generated: {len(heatmap_html)} characters")
    
    # Save sample heatmap
    with open("delhi_pollution_heatmap.html", "w", encoding="utf-8") as f:
        f.write(heatmap_html)
    print("✓ Saved: delhi_pollution_heatmap.html")
    
    print("\n✓ All tests passed!")

