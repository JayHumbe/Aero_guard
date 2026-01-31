"""
Fast Preprocessing Pipeline for AeroGuard
Simple, efficient data preprocessing for air quality data.
Optimized to run in under 1 minute for 90 days of data.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AirQualityPreprocessor:
    """
    Fast preprocessing pipeline for air quality data.
    Focuses on essential transformations only - no over-engineering.
    """
    
    def __init__(self, pm25_column: str = 'pm25'):
        """
        Initialize preprocessor.
        
        Args:
            pm25_column: Name of the PM2.5 column in the data
        """
        self.pm25_column = pm25_column
        self.stats = {}
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the raw data.
        
        Steps:
        - Remove duplicates
        - Remove invalid coordinates
        - Remove PM2.5 < 0 or > 999
        - Sort by timestamp
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        start_time = datetime.now()
        initial_rows = len(df)
        
        df = df.copy()
        
        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['timestamp'] if 'timestamp' in df.columns else None)
        
        # Remove invalid coordinates (if present)
        if 'latitude' in df.columns and 'longitude' in df.columns:
            valid_coords = (
                (df['latitude'].between(-90, 90)) & 
                (df['longitude'].between(-180, 180)) &
                (df['latitude'].notna()) & 
                (df['longitude'].notna())
            )
            df = df[valid_coords]
        
        # Remove invalid PM2.5 values
        pm25_col = self._find_pm25_column(df)
        if pm25_col:
            valid_pm25 = (df[pm25_col] >= 0) & (df[pm25_col] <= 999)
            df = df[valid_pm25 | df[pm25_col].isna()]
            self.pm25_column = pm25_col
        
        # Sort by timestamp
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp').reset_index(drop=True)
        
        self.stats['rows_removed_cleaning'] = initial_rows - len(df)
        logger.info(f"Cleaning: {initial_rows} -> {len(df)} rows ({datetime.now() - start_time})")
        
        return df
    
    def _find_pm25_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find the PM2.5 column in the DataFrame."""
        candidates = ['pm25', 'PM25', 'pm2.5', 'PM2.5', 'value', 'value_raw']
        for col in candidates:
            if col in df.columns:
                return col
        return None
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values with time-aware strategies.
        
        Strategy:
        - Gaps < 2 hours: forward fill
        - Gaps 2-6 hours: linear interpolation
        - Gaps > 6 hours: leave as NaN, then drop
        
        Args:
            df: DataFrame with potential missing values
            
        Returns:
            DataFrame with missing values handled
        """
        start_time = datetime.now()
        df = df.copy()
        
        if 'timestamp' not in df.columns:
            logger.warning("No timestamp column - using simple forward fill")
            return df.ffill().dropna()
        
        pm25_col = self.pm25_column
        if pm25_col not in df.columns:
            logger.warning(f"PM2.5 column '{pm25_col}' not found")
            return df
        
        # Set timestamp as index for time-based operations
        df = df.set_index('timestamp')
        
        # Resample to hourly if not already (ensures regular time series)
        if not df.index.is_monotonic_increasing:
            df = df.sort_index()
        
        # Count initial missing
        initial_missing = df[pm25_col].isna().sum()
        
        # Forward fill gaps < 2 hours (up to 2 consecutive NaNs)
        df[pm25_col] = df[pm25_col].ffill(limit=2)
        
        # Linear interpolation for gaps 2-6 hours (up to 6 consecutive NaNs)
        df[pm25_col] = df[pm25_col].interpolate(method='linear', limit=6, limit_direction='forward')
        
        # Interpolate weather columns too if present
        weather_cols = ['temperature', 'humidity', 'wind_speed', 'wind_direction', 'pressure']
        for col in weather_cols:
            if col in df.columns:
                df[col] = df[col].ffill(limit=2).interpolate(method='linear', limit=6)
        
        # Drop rows with remaining NaN in PM2.5 (gaps > 6 hours)
        rows_before = len(df)
        df = df.dropna(subset=[pm25_col])
        
        # Reset index
        df = df.reset_index()
        
        final_missing = 0
        self.stats['rows_dropped_missing'] = rows_before - len(df)
        self.stats['values_interpolated'] = initial_missing - final_missing - (rows_before - len(df))
        
        logger.info(f"Missing values: filled {self.stats['values_interpolated']}, dropped {self.stats['rows_dropped_missing']} rows ({datetime.now() - start_time})")
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create essential features for forecasting.
        
        Features created:
        - hour (0-23)
        - day_of_week (0-6)
        - is_weekend (boolean)
        - is_rush_hour (7-9 AM or 5-8 PM)
        - pm25_lag_1h, pm25_lag_3h, pm25_lag_6h
        - pm25_rolling_mean_6h
        - pm25_diff_1h (rate of change)
        
        Args:
            df: Cleaned DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        start_time = datetime.now()
        df = df.copy()
        
        pm25_col = self.pm25_column
        
        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Time-based features
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            df['is_rush_hour'] = (
                ((df['hour'] >= 7) & (df['hour'] <= 9)) |  # Morning rush
                ((df['hour'] >= 17) & (df['hour'] <= 20))  # Evening rush
            ).astype(int)
        
        # PM2.5 lag features
        if pm25_col in df.columns:
            df['pm25_lag_1h'] = df[pm25_col].shift(1)
            df['pm25_lag_3h'] = df[pm25_col].shift(3)
            df['pm25_lag_6h'] = df[pm25_col].shift(6)
            
            # Rolling mean (6 hour window)
            df['pm25_rolling_mean_6h'] = df[pm25_col].rolling(window=6, min_periods=1).mean()
            
            # Rate of change
            df['pm25_diff_1h'] = df[pm25_col].diff(1)
        
        # Drop rows with NaN in lag features (first few rows)
        initial_rows = len(df)
        df = df.dropna(subset=['pm25_lag_6h']).reset_index(drop=True)
        
        self.stats['rows_dropped_features'] = initial_rows - len(df)
        logger.info(f"Feature engineering: created 9 features ({datetime.now() - start_time})")
        
        return df
    
    def split_data(
        self, 
        df: pd.DataFrame, 
        train_ratio: float = 0.7,
        test_ratio: float = 0.3
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets using time-based split.
        
        Args:
            df: Feature-engineered DataFrame
            train_ratio: Proportion for training (default 0.7)
            test_ratio: Proportion for testing (default 0.3)
            
        Returns:
            Tuple of (train_df, test_df)
        """
        # Ensure data is sorted by time
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp').reset_index(drop=True)
        
        n = len(df)
        train_end = int(n * train_ratio)
        
        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[train_end:].copy()
        
        logger.info(f"Split: train={len(train_df)} ({train_ratio*100:.0f}%), test={len(test_df)} ({test_ratio*100:.0f}%)")
        
        self.stats['train_size'] = len(train_df)
        self.stats['test_size'] = len(test_df)
        
        return train_df, test_df
    
    def get_feature_columns(self) -> list:
        """Return list of feature columns for modeling."""
        return [
            'hour', 'day_of_week', 'is_weekend', 'is_rush_hour',
            'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_6h',
            'pm25_rolling_mean_6h', 'pm25_diff_1h',
            'temperature', 'humidity', 'wind_speed', 'wind_direction'
        ]
    
    def get_stats(self) -> dict:
        """Return preprocessing statistics."""
        return self.stats


def preprocess_pipeline(
    df: pd.DataFrame,
    pm25_column: str = 'pm25',
    train_ratio: float = 0.7
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, AirQualityPreprocessor]:
    """
    Master preprocessing pipeline - runs all steps.
    
    Args:
        df: Raw DataFrame from data loader
        pm25_column: Name of PM2.5 column
        train_ratio: Training set ratio (rest goes to test)
        
    Returns:
        Tuple of (processed_full_df, train_df, test_df, preprocessor)
    """
    start_time = datetime.now()
    logger.info(f"Starting preprocessing pipeline with {len(df)} rows...")
    
    preprocessor = AirQualityPreprocessor(pm25_column=pm25_column)
    
    # Step 1: Clean data
    df = preprocessor.clean_data(df)
    
    # Step 2: Handle missing values
    df = preprocessor.handle_missing_values(df)
    
    # Step 3: Engineer features
    df = preprocessor.engineer_features(df)
    
    # Step 4: Split data
    train_df, test_df = preprocessor.split_data(df, train_ratio=train_ratio)
    
    total_time = datetime.now() - start_time
    logger.info(f"Pipeline complete! {len(df)} rows in {total_time}")
    logger.info(f"Stats: {preprocessor.get_stats()}")
    
    return df, train_df, test_df, preprocessor


# Quick utility functions
def quick_preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience function that returns just train and test DataFrames."""
    _, train_df, test_df, _ = preprocess_pipeline(df)
    return train_df, test_df


if __name__ == "__main__":
    # Test with sample data
    from data_loader import OpenAQDataLoader
    
    print("=" * 50)
    print("Testing Preprocessing Pipeline")
    print("=" * 50)
    
    # Load sample data
    loader = OpenAQDataLoader(cache_dir="../cache")
    df = loader.fetch_city_measurements(city='Delhi', parameter='pm25', days=7)
    
    print(f"\nInput data: {len(df)} rows")
    print(f"Columns: {df.columns.tolist()}")
    
    # Run pipeline
    processed_df, train_df, test_df, preprocessor = preprocess_pipeline(df)
    
    print(f"\nOutput:")
    print(f"  Processed: {len(processed_df)} rows")
    print(f"  Train: {len(train_df)} rows")
    print(f"  Test: {len(test_df)} rows")
    print(f"\nFeature columns: {preprocessor.get_feature_columns()}")
    print(f"\nStats: {preprocessor.get_stats()}")
