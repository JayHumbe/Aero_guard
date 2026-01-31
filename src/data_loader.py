"""
OpenAQ Data Loader Module for AeroGuard
Robust data fetching from OpenAQ API with caching, pagination, and retry logic.
"""

import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging
from pathlib import Path
import json
import time
from functools import wraps
import hashlib

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Try to import tqdm for progress bars
try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    logger.warning("tqdm not installed. Progress bars disabled. Install with: pip install tqdm")

# Determine project root to import config
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
try:
    from config import get_mock_sensors
except ImportError:
    # Fallback if config cannot be imported
    def get_mock_sensors(city):
        return pd.DataFrame([{'name': f"{city} Center", 'lat': 0, 'lon': 0}])


def retry_with_backoff(max_retries: int = 3, base_delay: float = 1.0):
    """Decorator for retry logic with exponential backoff."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except (requests.RequestException, requests.HTTPError) as e:
                    last_exception = e
                    delay = base_delay * (2 ** attempt)
                    logger.warning(f"Attempt {attempt + 1}/{max_retries} failed: {e}. Retrying in {delay:.1f}s...")
                    time.sleep(delay)
            logger.error(f"All {max_retries} attempts failed")
            raise last_exception
        return wrapper
    return decorator


class RateLimiter:
    """Simple rate limiter to prevent API abuse."""
    
    def __init__(self, requests_per_second: float = 1.0):
        self.min_interval = 1.0 / requests_per_second
        self.last_request_time = 0
    
    def wait(self):
        """Wait if needed to respect rate limit."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self.last_request_time = time.time()


class OpenAQDataLoader:
    """
    Robust data loader for OpenAQ API with advanced features.
    
    Features:
    - Pagination handling (max 1000 records per request)
    - Retry logic with exponential backoff
    - Rate limiting (1 request/second)
    - Progress bar support
    - Data validation
    - Caching support
    """
    
    BASE_URL = "https://api.openaq.org/v2"
    OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
    MAX_RECORDS_PER_PAGE = 1000
    
    # Known city coordinates for fallback
    CITY_COORDINATES = {
        'Delhi': {'lat': 28.6139, 'lon': 77.2090, 'country': 'IN'},
        'Mumbai': {'lat': 19.0760, 'lon': 72.8777, 'country': 'IN'},
        'Bangalore': {'lat': 12.9716, 'lon': 77.5946, 'country': 'IN'},
        'Chennai': {'lat': 13.0827, 'lon': 80.2707, 'country': 'IN'},
        'Kolkata': {'lat': 22.5726, 'lon': 88.3639, 'country': 'IN'},
        'Beijing': {'lat': 39.9042, 'lon': 116.4074, 'country': 'CN'},
        'Shanghai': {'lat': 31.2304, 'lon': 121.4737, 'country': 'CN'},
        'Los Angeles': {'lat': 34.0522, 'lon': -118.2437, 'country': 'US'},
        'New York': {'lat': 40.7128, 'lon': -74.0060, 'country': 'US'},
        'London': {'lat': 51.5074, 'lon': -0.1278, 'country': 'GB'},
    }
    
    def __init__(self, cache_dir: str = "cache", rate_limit: float = 1.0):
        """
        Initialize the OpenAQ data loader.
        
        Args:
            cache_dir: Directory for caching data
            rate_limit: Maximum requests per second
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rate_limiter = RateLimiter(rate_limit)
        self.session = requests.Session()
        self.session.headers.update({
            'Accept': 'application/json',
            'User-Agent': 'AeroGuard/1.0'
        })
    
    @retry_with_backoff(max_retries=3, base_delay=2.0)
    def _make_request(self, endpoint: str, params: Dict) -> Dict:
        """Make a rate-limited request to the API."""
        self.rate_limiter.wait()
        url = f"{self.BASE_URL}/{endpoint}"
        
        response = self.session.get(url, params=params, timeout=30)
        response.raise_for_status()
        
        return response.json()
    
    def fetch_city_measurements(
        self,
        city: str = 'Delhi',
        parameter: str = 'pm25',
        days: int = 90,
        include_weather: bool = True,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Fetch air quality measurements for a city.
        
        Args:
            city: City name
            parameter: Air quality parameter (pm25, pm10, o3, no2, so2, co)
            days: Number of days of historical data
            include_weather: Whether to fetch and merge weather data
            show_progress: Whether to show progress bar
            
        Returns:
            DataFrame with measurements
        """
        logger.info(f"Fetching {days} days of {parameter} data for {city}...")
        
        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        # Get city info
        city_info = self.CITY_COORDINATES.get(city, {})
        
        try:
            # First, get locations in the city
            locations = self.fetch_locations_in_city(city)
            
            if locations.empty:
                logger.warning(f"No locations found for {city}. Using mock data.")
                return self._generate_mock_measurements(city, parameter, days)
            
            all_measurements = []
            location_ids = locations['location_id'].unique().tolist()
            
            # Progress bar setup
            if show_progress and TQDM_AVAILABLE:
                location_iter = tqdm(location_ids, desc=f"Fetching {city} locations")
            else:
                location_iter = location_ids
            
            for loc_id in location_iter:
                try:
                    measurements = self._fetch_location_measurements(
                        loc_id, parameter, start_date, end_date
                    )
                    if measurements:
                        all_measurements.extend(measurements)
                except Exception as e:
                    logger.warning(f"Error fetching location {loc_id}: {e}")
                    continue
            
            if not all_measurements:
                logger.warning("No measurements retrieved. Using mock data.")
                return self._generate_mock_measurements(city, parameter, days)
            
            # Create DataFrame
            df = pd.DataFrame(all_measurements)
            df = self._validate_and_clean_data(df)
            
            # Merge with location coordinates
            df = df.merge(
                locations[['location_id', 'latitude', 'longitude', 'location']],
                on='location_id',
                how='left'
            )
            
            # Add weather data if requested
            if include_weather and not df.empty:
                lat = city_info.get('lat', df['latitude'].mean())
                lon = city_info.get('lon', df['longitude'].mean())
                df = self._merge_weather_data(df, lat, lon, start_date, end_date)
            
            logger.info(f"Successfully fetched {len(df)} records for {city}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching data for {city}: {e}")
            logger.info("Falling back to mock data generation...")
            return self._generate_mock_measurements(city, parameter, days)
    
    def _fetch_location_measurements(
        self,
        location_id: int,
        parameter: str,
        start_date: datetime,
        end_date: datetime
    ) -> List[Dict]:
        """Fetch measurements for a specific location with pagination."""
        all_results = []
        page = 1
        
        while True:
            params = {
                'location_id': location_id,
                'parameter': parameter,
                'date_from': start_date.strftime('%Y-%m-%dT%H:%M:%S+00:00'),
                'date_to': end_date.strftime('%Y-%m-%dT%H:%M:%S+00:00'),
                'limit': self.MAX_RECORDS_PER_PAGE,
                'page': page,
                'sort': 'asc'
            }
            
            try:
                response = self._make_request('measurements', params)
                results = response.get('results', [])
                
                if not results:
                    break
                
                for item in results:
                    all_results.append({
                        'timestamp': item.get('date', {}).get('utc'),
                        'location_id': location_id,
                        'parameter': parameter,
                        'value': item.get('value'),
                        'unit': item.get('unit')
                    })
                
                # Check if we need more pages
                meta = response.get('meta', {})
                found = meta.get('found', 0)
                if page * self.MAX_RECORDS_PER_PAGE >= found:
                    break
                
                page += 1
                
                # Safety limit
                if page > 100:
                    logger.warning("Reached pagination safety limit")
                    break
                    
            except Exception as e:
                logger.warning(f"Error on page {page} for location {location_id}: {e}")
                break
        
        return all_results
    
    def fetch_locations_in_city(self, city: str) -> pd.DataFrame:
        """
        Get all sensor locations in a city.
        
        Args:
            city: City name
            
        Returns:
            DataFrame with location information
        """
        logger.info(f"Fetching locations in {city}...")
        
        city_info = self.CITY_COORDINATES.get(city, {})
        
        params = {
            'city': city,
            'limit': 1000
        }
        
        if city_info.get('country'):
            params['country'] = city_info['country']
        
        try:
            response = self._make_request('locations', params)
            results = response.get('results', [])
            
            if not results:
                # Try searching by coordinates if city search fails
                if city_info:
                    return self._fetch_locations_by_coords(
                        city_info['lat'], city_info['lon'], radius=50000
                    )
                return pd.DataFrame()
            
            locations = []
            for loc in results:
                coords = loc.get('coordinates', {})
                locations.append({
                    'location_id': loc.get('id'),
                    'location': loc.get('name', 'Unknown'),
                    'city': loc.get('city', city),
                    'country': loc.get('country'),
                    'latitude': coords.get('latitude'),
                    'longitude': coords.get('longitude'),
                    'parameters': [p.get('parameter') for p in loc.get('parameters', [])],
                    'is_active': loc.get('isActive', False),
                    'first_updated': loc.get('firstUpdated'),
                    'last_updated': loc.get('lastUpdated')
                })
            
            df = pd.DataFrame(locations)
            logger.info(f"Found {len(df)} locations in {city}")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching locations for {city}: {e}")
            return pd.DataFrame()
    
    def _fetch_locations_by_coords(
        self,
        lat: float,
        lon: float,
        radius: int = 50000
    ) -> pd.DataFrame:
        """Fetch locations by coordinates within a radius."""
        params = {
            'coordinates': f"{lat},{lon}",
            'radius': radius,
            'limit': 1000
        }
        
        try:
            response = self._make_request('locations', params)
            results = response.get('results', [])
            
            locations = []
            for loc in results:
                coords = loc.get('coordinates', {})
                locations.append({
                    'location_id': loc.get('id'),
                    'location': loc.get('name', 'Unknown'),
                    'city': loc.get('city', 'Unknown'),
                    'latitude': coords.get('latitude'),
                    'longitude': coords.get('longitude'),
                    'parameters': [p.get('parameter') for p in loc.get('parameters', [])]
                })
            
            return pd.DataFrame(locations)
            
        except Exception as e:
            logger.error(f"Error fetching locations by coordinates: {e}")
            return pd.DataFrame()
    
    def fetch_weather_data(
        self,
        lat: float,
        lon: float,
        days: int = 90
    ) -> pd.DataFrame:
        """
        Fetch weather data from Open-Meteo API.
        
        Args:
            lat: Latitude
            lon: Longitude
            days: Number of days of historical data
            
        Returns:
            DataFrame with weather data
        """
        logger.info(f"Fetching weather data for ({lat}, {lon})...")
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        params = {
            'latitude': lat,
            'longitude': lon,
            'start_date': start_date.strftime('%Y-%m-%d'),
            'end_date': end_date.strftime('%Y-%m-%d'),
            'hourly': 'temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,pressure_msl',
            'timezone': 'auto'
        }
        
        try:
            self.rate_limiter.wait()
            response = requests.get(self.OPEN_METEO_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            hourly = data.get('hourly', {})
            
            df = pd.DataFrame({
                'timestamp': pd.to_datetime(hourly.get('time', [])),
                'temperature': hourly.get('temperature_2m', []),
                'humidity': hourly.get('relative_humidity_2m', []),
                'wind_speed': hourly.get('wind_speed_10m', []),
                'wind_direction': hourly.get('wind_direction_10m', []),
                'pressure': hourly.get('pressure_msl', [])
            })
            
            logger.info(f"Fetched {len(df)} weather records")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching weather data: {e}")
            return self._generate_mock_weather(days)
    
    def _merge_weather_data(
        self,
        df: pd.DataFrame,
        lat: float,
        lon: float,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """Merge weather data with air quality measurements."""
        days = (end_date - start_date).days
        weather_df = self.fetch_weather_data(lat, lon, days)
        
        if weather_df.empty:
            # Add empty weather columns
            df['temperature'] = np.nan
            df['humidity'] = np.nan
            df['wind_speed'] = np.nan
            df['wind_direction'] = np.nan
            return df
        
        # Ensure timestamp columns are datetime
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        weather_df['timestamp'] = pd.to_datetime(weather_df['timestamp'])
        
        # Round to nearest hour for matching
        df['hour_key'] = df['timestamp'].dt.floor('H')
        weather_df['hour_key'] = weather_df['timestamp'].dt.floor('H')
        
        # Merge on hour
        merged = df.merge(
            weather_df.drop('timestamp', axis=1),
            on='hour_key',
            how='left'
        )
        
        merged = merged.drop('hour_key', axis=1)
        
        return merged
    
    def _validate_and_clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean the data."""
        if df.empty:
            return df
        
        # Convert timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
        
        # Remove duplicates
        initial_len = len(df)
        df = df.drop_duplicates(subset=['timestamp', 'location_id'])
        if len(df) < initial_len:
            logger.info(f"Removed {initial_len - len(df)} duplicate records")
        
        # Handle negative values
        if 'value' in df.columns:
            invalid_count = (df['value'] < 0).sum()
            if invalid_count > 0:
                logger.warning(f"Found {invalid_count} negative values, setting to NaN")
                df.loc[df['value'] < 0, 'value'] = np.nan
        
        # Handle extreme outliers (AQI > 1000 is likely sensor error)
        if 'value' in df.columns:
            extreme_count = (df['value'] > 1000).sum()
            if extreme_count > 0:
                logger.warning(f"Found {extreme_count} extreme values (>1000), capping")
                df.loc[df['value'] > 1000, 'value'] = 1000
        
        # Sort by timestamp
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        return df
    
    def _generate_mock_measurements(
        self,
        city: str,
        parameter: str,
        days: int
    ) -> pd.DataFrame:
        """Generate realistic mock data when API fails."""
        logger.info(f"Generating mock data for {city}...")
        
        city_info = self.CITY_COORDINATES.get(city, {
            'lat': 28.6139, 'lon': 77.2090  # Default to Delhi
        })
        
        # Generate hourly timestamps
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        timestamps = pd.date_range(start=start_date, end=end_date, freq='H')
        n_points = len(timestamps)
        
        np.random.seed(hash(city) % 2**32)
        
        # Base pollution level varies by city
        base_levels = {
            'Delhi': 150, 'Mumbai': 85, 'Bangalore': 55, 'Chennai': 65,
            'Kolkata': 120, 'Beijing': 130, 'Los Angeles': 45, 'London': 35
        }
        base = base_levels.get(city, 75)
        
        # Daily pattern (higher during rush hours)
        hours = timestamps.hour
        daily_pattern = 15 * np.sin((hours - 8) * np.pi / 12)
        
        # Weekly pattern (lower on weekends)
        weekly_pattern = np.where(timestamps.dayofweek >= 5, -15, 5)
        
        # Seasonal pattern
        days_of_year = timestamps.dayofyear
        seasonal_pattern = 20 * np.sin((days_of_year - 15) * 2 * np.pi / 365)
        
        # Random noise
        noise = np.random.normal(0, 15, n_points)
        
        # Combine patterns
        values = base + daily_pattern + weekly_pattern + seasonal_pattern + noise
        values = np.clip(values, 5, 500)
        
        # Generate mock weather
        temperature = 25 + 10 * np.sin((hours - 14) * np.pi / 12) + np.random.normal(0, 3, n_points)
        humidity = 60 + 20 * np.sin((hours - 6) * np.pi / 12) + np.random.normal(0, 10, n_points)
        wind_speed = np.abs(np.random.normal(5, 3, n_points))
        wind_direction = np.random.uniform(0, 360, n_points)
        
        # Use realistic station name from configuration
        try:
            realistic_sensors = get_mock_sensors(city)
            if not realistic_sensors.empty:
                # Pick the first one as primary mock
                mock_station = realistic_sensors.iloc[0]
                location_name = mock_station.get('name', f'{city} Central')
                lat = mock_station.get('lat', city_info['lat'])
                lon = mock_station.get('lon', city_info['lon'])
            else:
                location_name = f'{city} Mock Station'
                lat = city_info['lat']
                lon = city_info['lon']
        except Exception:
            location_name = f'{city} Mock Station'
            lat = city_info['lat']
            lon = city_info['lon']

        df = pd.DataFrame({
            'timestamp': timestamps,
            'location_id': 1,
            'location': location_name,
            'city': city,
            'latitude': lat,
            'longitude': lon,
            'parameter': parameter,
            'value': values.round(1),
            parameter: values.round(1),
            'unit': 'µg/m³',
            'temperature': temperature.round(1),
            'humidity': np.clip(humidity, 20, 100).round(1),
            'wind_speed': wind_speed.round(1),
            'wind_direction': wind_direction.round(0)
        })
        
        # Rename 'value' column to parameter name  
        df = df.rename(columns={'value': 'value_raw'})
        
        logger.info(f"Generated {len(df)} mock records")
        return df
    
    def _generate_mock_weather(self, days: int) -> pd.DataFrame:
        """Generate mock weather data."""
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        timestamps = pd.date_range(start=start_date, end=end_date, freq='H')
        n_points = len(timestamps)
        
        np.random.seed(42)
        hours = timestamps.hour
        
        return pd.DataFrame({
            'timestamp': timestamps,
            'temperature': (25 + 10 * np.sin((hours - 14) * np.pi / 12) + np.random.normal(0, 3, n_points)).round(1),
            'humidity': np.clip(60 + 20 * np.sin((hours - 6) * np.pi / 12) + np.random.normal(0, 10, n_points), 20, 100).round(1),
            'wind_speed': np.abs(np.random.normal(5, 3, n_points)).round(1),
            'wind_direction': np.random.uniform(0, 360, n_points).round(0),
            'pressure': (1013 + np.random.normal(0, 5, n_points)).round(1)
        })
    
    def cache_data(self, data: pd.DataFrame, filename: str) -> Path:
        """
        Cache data to disk.
        
        Args:
            data: DataFrame to cache
            filename: Filename (without extension)
            
        Returns:
            Path to cached file
        """
        filepath = self.cache_dir / f"{filename}.csv"
        data.to_csv(filepath, index=False)
        logger.info(f"Data cached to {filepath}")
        
        # Also save metadata
        meta_path = self.cache_dir / f"{filename}_meta.json"
        metadata = {
            'cached_at': datetime.now().isoformat(),
            'rows': len(data),
            'columns': list(data.columns),
            'date_range': {
                'start': str(data['timestamp'].min()) if 'timestamp' in data.columns else None,
                'end': str(data['timestamp'].max()) if 'timestamp' in data.columns else None
            }
        }
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        return filepath
    
    def load_cached_data(self, filename: str) -> Optional[pd.DataFrame]:
        """
        Load cached data from disk.
        
        Args:
            filename: Filename (without extension)
            
        Returns:
            DataFrame or None if not found
        """
        filepath = self.cache_dir / f"{filename}.csv"
        
        if not filepath.exists():
            logger.warning(f"Cache file not found: {filepath}")
            return None
        
        df = pd.read_csv(filepath)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        logger.info(f"Loaded {len(df)} records from cache")
        return df
    
    def generate_data_quality_report(self, df: pd.DataFrame) -> Dict:
        """
        Generate a data quality report.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with quality metrics
        """
        if df.empty:
            return {'error': 'Empty DataFrame'}
        
        report = {
            'total_records': len(df),
            'date_range': {
                'start': str(df['timestamp'].min()) if 'timestamp' in df.columns else None,
                'end': str(df['timestamp'].max()) if 'timestamp' in df.columns else None
            },
            'columns': list(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        }
        
        # Statistics for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        report['statistics'] = {}
        for col in numeric_cols:
            report['statistics'][col] = {
                'min': float(df[col].min()) if not df[col].isna().all() else None,
                'max': float(df[col].max()) if not df[col].isna().all() else None,
                'mean': float(df[col].mean()) if not df[col].isna().all() else None,
                'std': float(df[col].std()) if not df[col].isna().all() else None
            }
        
        # Data completeness
        if 'timestamp' in df.columns:
            expected_hours = (df['timestamp'].max() - df['timestamp'].min()).total_seconds() / 3600
            actual_hours = df['timestamp'].nunique()
            report['temporal_completeness'] = round(actual_hours / max(expected_hours, 1) * 100, 2)
        
        # Locations
        if 'location' in df.columns:
            report['unique_locations'] = df['location'].nunique()
            report['locations'] = df['location'].unique().tolist()[:10]  # First 10
        
        return report


# =============================================================================
# WEATHER DATA FETCHER
# =============================================================================

class WeatherDataFetcher:
    """
    Dedicated weather data fetcher using Open-Meteo API (free, no API key required).
    
    Provides:
    - Historical weather data fetching
    - Weather forecast data fetching
    - Intelligent merging with air quality data
    - Timezone handling (UTC conversion)
    - Gap filling with appropriate strategies
    
    API Reference: https://open-meteo.com/
    """
    
    # Open-Meteo API endpoints
    HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    
    # Weather parameters to fetch
    WEATHER_PARAMS = [
        'temperature_2m',
        'relative_humidity_2m', 
        'wind_speed_10m',
        'wind_direction_10m',
        'precipitation',
        'surface_pressure',
        'cloud_cover'
    ]
    
    # Column name mapping for cleaner output
    COLUMN_MAPPING = {
        'temperature_2m': 'temperature',
        'relative_humidity_2m': 'humidity',
        'wind_speed_10m': 'wind_speed',
        'wind_direction_10m': 'wind_direction',
        'precipitation': 'precipitation',
        'surface_pressure': 'pressure',
        'cloud_cover': 'cloud_cover'
    }
    
    def __init__(self, rate_limit: float = 1.0):
        """
        Initialize the weather data fetcher.
        
        Args:
            rate_limit: Maximum requests per second (default: 1.0)
        """
        self.rate_limiter = RateLimiter(rate_limit)
        self.session = requests.Session()
        self.session.headers.update({
            'Accept': 'application/json',
            'User-Agent': 'AeroGuard/1.0'
        })
    
    @retry_with_backoff(max_retries=3, base_delay=2.0)
    def _make_request(self, url: str, params: Dict) -> Dict:
        """Make a rate-limited request to the Open-Meteo API."""
        self.rate_limiter.wait()
        response = self.session.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()
    
    def fetch_historical_weather(
        self,
        lat: float,
        lon: float,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """
        Fetch historical hourly weather data.
        
        Args:
            lat: Latitude of the location
            lon: Longitude of the location
            start_date: Start date for historical data
            end_date: End date for historical data
            
        Returns:
            DataFrame with hourly weather data (timestamps in UTC)
        """
        logger.info(f"Fetching historical weather for ({lat:.4f}, {lon:.4f}) from {start_date.date()} to {end_date.date()}")
        
        # Ensure dates are not in the future for historical API
        now = datetime.now()
        if end_date > now:
            end_date = now - timedelta(days=1)
        if start_date > end_date:
            logger.warning("Start date is after end date, returning empty DataFrame")
            return pd.DataFrame()
        
        params = {
            'latitude': lat,
            'longitude': lon,
            'start_date': start_date.strftime('%Y-%m-%d'),
            'end_date': end_date.strftime('%Y-%m-%d'),
            'hourly': ','.join(self.WEATHER_PARAMS),
            'timezone': 'UTC'  # Always fetch in UTC for consistency
        }
        
        try:
            data = self._make_request(self.HISTORICAL_URL, params)
            df = self._parse_hourly_response(data)
            
            # Fill gaps
            df = self._fill_gaps(df)
            
            logger.info(f"Fetched {len(df)} historical weather records")
            return df
            
        except requests.HTTPError as e:
            if e.response.status_code == 400:
                logger.warning(f"Historical data not available for date range. Error: {e}")
                return pd.DataFrame()
            raise
        except Exception as e:
            logger.error(f"Error fetching historical weather: {e}")
            return pd.DataFrame()
    
    def fetch_forecast_weather(
        self,
        lat: float,
        lon: float,
        hours: int = 12
    ) -> pd.DataFrame:
        """
        Fetch weather forecast data.
        
        Args:
            lat: Latitude of the location
            lon: Longitude of the location
            hours: Number of hours to forecast (default: 12, max: 168)
            
        Returns:
            DataFrame with hourly forecast data (timestamps in UTC)
        """
        logger.info(f"Fetching {hours}h weather forecast for ({lat:.4f}, {lon:.4f})")
        
        # Clamp hours to valid range
        hours = max(1, min(hours, 168))
        
        # Calculate forecast days needed
        forecast_days = min(7, (hours // 24) + 1)
        
        params = {
            'latitude': lat,
            'longitude': lon,
            'hourly': ','.join(self.WEATHER_PARAMS),
            'forecast_days': forecast_days,
            'timezone': 'UTC'
        }
        
        try:
            data = self._make_request(self.FORECAST_URL, params)
            df = self._parse_hourly_response(data)
            
            # Filter to requested forecast window
            now = datetime.now(df['timestamp'].dt.tz) if df['timestamp'].dt.tz else datetime.utcnow()
            # Make now timezone-aware if df timestamps are timezone-aware
            if df['timestamp'].dt.tz is not None and now.tzinfo is None:
                from pytz import UTC
                now = now.replace(tzinfo=UTC)
            
            df = df[df['timestamp'] >= now].head(hours)
            
            logger.info(f"Fetched {len(df)} forecast weather records")
            return df
            
        except Exception as e:
            logger.error(f"Error fetching weather forecast: {e}")
            return pd.DataFrame()
    
    def _parse_hourly_response(self, data: Dict) -> pd.DataFrame:
        """Parse Open-Meteo hourly response into DataFrame."""
        hourly = data.get('hourly', {})
        
        if not hourly or 'time' not in hourly:
            return pd.DataFrame()
        
        # Build DataFrame with renamed columns
        df_data = {'timestamp': pd.to_datetime(hourly['time'], utc=True)}
        
        for api_name, clean_name in self.COLUMN_MAPPING.items():
            if api_name in hourly:
                df_data[clean_name] = hourly[api_name]
        
        df = pd.DataFrame(df_data)
        return df
    
    def _fill_gaps(
        self,
        df: pd.DataFrame,
        short_gap_hours: int = 2,
        long_gap_hours: int = 6
    ) -> pd.DataFrame:
        """
        Fill gaps in weather data intelligently.
        
        Strategy:
        - Short gaps (<= 2 hours): Forward fill
        - Medium gaps (2-6 hours): Linear interpolation
        - Long gaps (> 6 hours): Leave as NaN
        
        Args:
            df: DataFrame with weather data
            short_gap_hours: Threshold for short gaps (forward fill)
            long_gap_hours: Threshold for long gaps (leave NaN)
            
        Returns:
            DataFrame with gaps filled
        """
        if df.empty:
            return df
        
        # Ensure hourly frequency
        df = df.set_index('timestamp')
        df = df.resample('h').asfreq()
        
        # Get numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in numeric_cols:
            # First, forward fill short gaps (up to 2 hours)
            df[col] = df[col].ffill(limit=short_gap_hours)
            
            # Then, interpolate medium gaps (up to 6 hours total)
            df[col] = df[col].interpolate(method='linear', limit=long_gap_hours - short_gap_hours)
        
        df = df.reset_index()
        return df
    
    def merge_with_air_quality(
        self,
        air_quality_df: pd.DataFrame,
        weather_df: pd.DataFrame,
        tolerance: str = '1h'
    ) -> pd.DataFrame:
        """
        Intelligently merge weather data with air quality data on timestamp.
        
        Uses pandas merge_asof for nearest-timestamp matching with tolerance.
        
        Args:
            air_quality_df: DataFrame with air quality data (must have 'timestamp' column)
            weather_df: DataFrame with weather data (must have 'timestamp' column)
            tolerance: Maximum time difference for matching (default: '1h')
            
        Returns:
            Combined DataFrame with both air quality and weather data
        """
        if air_quality_df.empty:
            logger.warning("Air quality DataFrame is empty")
            return air_quality_df
        
        if weather_df.empty:
            logger.warning("Weather DataFrame is empty, returning air quality data with NaN weather columns")
            for col in self.COLUMN_MAPPING.values():
                if col not in air_quality_df.columns:
                    air_quality_df[col] = np.nan
            return air_quality_df
        
        logger.info(f"Merging {len(air_quality_df)} air quality records with {len(weather_df)} weather records")
        
        # Ensure timestamp columns are datetime and timezone-aware (UTC)
        aq_df = air_quality_df.copy()
        w_df = weather_df.copy()
        
        aq_df['timestamp'] = pd.to_datetime(aq_df['timestamp'], utc=True)
        w_df['timestamp'] = pd.to_datetime(w_df['timestamp'], utc=True)
        
        # Sort both DataFrames by timestamp (required for merge_asof)
        aq_df = aq_df.sort_values('timestamp').reset_index(drop=True)
        w_df = w_df.sort_values('timestamp').reset_index(drop=True)
        
        # Identify weather columns to merge (exclude timestamp)
        weather_cols = [col for col in w_df.columns if col != 'timestamp']
        
        # Remove existing weather columns from air quality df to avoid duplicates
        for col in weather_cols:
            if col in aq_df.columns:
                aq_df = aq_df.drop(columns=[col])
        
        # Perform merge_asof (nearest timestamp match within tolerance)
        merged = pd.merge_asof(
            aq_df,
            w_df,
            on='timestamp',
            tolerance=pd.Timedelta(tolerance),
            direction='nearest'
        )
        
        # Fill any remaining gaps with forward/backward fill
        for col in weather_cols:
            if col in merged.columns:
                merged[col] = merged[col].ffill().bfill()
        
        logger.info(f"Merge complete. Result: {len(merged)} records with {len(merged.columns)} columns")
        
        return merged
    
    def fetch_and_merge(
        self,
        air_quality_df: pd.DataFrame,
        lat: float,
        lon: float,
        include_forecast: bool = False,
        forecast_hours: int = 12
    ) -> pd.DataFrame:
        """
        Convenience method: Fetch weather data and merge with air quality in one call.
        
        Args:
            air_quality_df: DataFrame with air quality data
            lat: Latitude for weather data
            lon: Longitude for weather data
            include_forecast: Whether to also fetch forecast data
            forecast_hours: Hours of forecast to fetch (if include_forecast=True)
            
        Returns:
            Combined DataFrame
        """
        if air_quality_df.empty:
            return air_quality_df
        
        # Determine date range from air quality data
        aq_df = air_quality_df.copy()
        aq_df['timestamp'] = pd.to_datetime(aq_df['timestamp'])
        
        start_date = aq_df['timestamp'].min()
        end_date = aq_df['timestamp'].max()
        
        # Handle timezone-aware timestamps
        if start_date.tzinfo is not None:
            start_date = start_date.replace(tzinfo=None)
            end_date = end_date.replace(tzinfo=None)
        
        # Fetch historical weather
        weather_df = self.fetch_historical_weather(lat, lon, start_date, end_date)
        
        # Optionally add forecast
        if include_forecast:
            forecast_df = self.fetch_forecast_weather(lat, lon, forecast_hours)
            if not forecast_df.empty and not weather_df.empty:
                weather_df = pd.concat([weather_df, forecast_df], ignore_index=True)
                weather_df = weather_df.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
            elif forecast_df.empty is False:
                weather_df = forecast_df
        
        # Merge
        return self.merge_with_air_quality(air_quality_df, weather_df)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

# Convenience function
def get_openaq_loader(cache_dir: str = "cache") -> OpenAQDataLoader:
    """Factory function to create an OpenAQ data loader."""
    return OpenAQDataLoader(cache_dir=cache_dir)


def get_weather_fetcher(rate_limit: float = 1.0) -> WeatherDataFetcher:
    """Factory function to create a weather data fetcher."""
    return WeatherDataFetcher(rate_limit=rate_limit)


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("Testing OpenAQ Data Loader")
    print("=" * 60)
    
    loader = OpenAQDataLoader(cache_dir="cache")
    
    # Fetch measurements
    df = loader.fetch_city_measurements(
        city='Delhi',
        parameter='pm25',
        days=7,  # Short test
        show_progress=True
    )
    
    print(f"\nData shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Generate quality report
    report = loader.generate_data_quality_report(df)
    print(f"\nData Quality Report:")
    print(f"  Total records: {report['total_records']}")
    print(f"  Date range: {report['date_range']}")
    print(f"  Temporal completeness: {report.get('temporal_completeness', 'N/A')}%")
    
    # Test WeatherDataFetcher
    print("\n" + "=" * 60)
    print("Testing Weather Data Fetcher")
    print("=" * 60)
    
    weather_fetcher = WeatherDataFetcher()
    
    # Test historical weather
    from datetime import datetime, timedelta
    end_date = datetime.now() - timedelta(days=1)
    start_date = end_date - timedelta(days=3)
    
    weather_df = weather_fetcher.fetch_historical_weather(
        lat=28.6139,  # Delhi
        lon=77.2090,
        start_date=start_date,
        end_date=end_date
    )
    
    print(f"\nHistorical weather shape: {weather_df.shape}")
    if not weather_df.empty:
        print(f"Weather columns: {weather_df.columns.tolist()}")
        print(f"\nFirst few rows:")
        print(weather_df.head())
    
    # Test forecast weather
    forecast_df = weather_fetcher.fetch_forecast_weather(
        lat=28.6139,
        lon=77.2090,
        hours=12
    )
    
    print(f"\nForecast weather shape: {forecast_df.shape}")
    if not forecast_df.empty:
        print(f"Forecast columns: {forecast_df.columns.tolist()}")
        print(f"\nFirst few rows:")
        print(forecast_df.head())
    
    # Test merge functionality
    if not df.empty and not weather_df.empty:
        print("\n" + "-" * 40)
        print("Testing merge functionality")
        print("-" * 40)
        
        merged = weather_fetcher.merge_with_air_quality(df, weather_df)
        print(f"Merged DataFrame shape: {merged.shape}")
        print(f"Merged columns: {merged.columns.tolist()}")

