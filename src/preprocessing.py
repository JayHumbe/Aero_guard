"""
Preprocessing Module for AeroGuard
Handles data cleaning, transformation, and feature engineering for air quality data.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
from typing import Tuple, List, Optional, Dict, Union
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AirQualityPreprocessor:
    """
    Comprehensive preprocessor for air quality data.
    Handles missing values, outliers, feature engineering, and scaling.
    """
    
    def __init__(self, scaling_method: str = 'standard'):
        """
        Initialize the preprocessor.
        
        Args:
            scaling_method: Method for scaling ('standard', 'minmax', 'robust')
        """
        self.scaling_method = scaling_method
        self.scaler = self._get_scaler(scaling_method)
        self.imputer = None
        self.feature_columns = None
        self.fitted = False
        
    def _get_scaler(self, method: str):
        """Get the appropriate scaler based on method."""
        scalers = {
            'standard': StandardScaler(),
            'minmax': MinMaxScaler(),
            'robust': RobustScaler()
        }
        return scalers.get(method, StandardScaler())
    
    def fit(self, df: pd.DataFrame, target_col: str = 'aqi') -> 'AirQualityPreprocessor':
        """
        Fit the preprocessor on training data.
        
        Args:
            df: Training DataFrame
            target_col: Name of the target column
            
        Returns:
            self
        """
        df_clean = self._initial_cleaning(df.copy())
        
        # Store feature columns (excluding target and timestamp)
        exclude_cols = [target_col, 'timestamp', 'date', 'city']
        self.feature_columns = [col for col in df_clean.select_dtypes(include=[np.number]).columns 
                                if col not in exclude_cols]
        
        # Fit imputer
        self.imputer = KNNImputer(n_neighbors=5)
        self.imputer.fit(df_clean[self.feature_columns])
        
        # Fit scaler
        self.scaler.fit(df_clean[self.feature_columns])
        
        self.fitted = True
        logger.info(f"Preprocessor fitted on {len(self.feature_columns)} features")
        
        return self
    
    def transform(self, df: pd.DataFrame, target_col: str = 'aqi') -> pd.DataFrame:
        """
        Transform the data using fitted preprocessor.
        
        Args:
            df: DataFrame to transform
            target_col: Name of the target column
            
        Returns:
            Transformed DataFrame
        """
        if not self.fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        df_clean = self._initial_cleaning(df.copy())
        df_features = self._engineer_features(df_clean)
        
        # Impute missing values
        feature_data = df_features[self.feature_columns].copy()
        imputed_data = self.imputer.transform(feature_data)
        
        # Scale features
        scaled_data = self.scaler.transform(imputed_data)
        
        # Create result DataFrame
        result = df_features.copy()
        result[self.feature_columns] = scaled_data
        
        return result
    
    def fit_transform(self, df: pd.DataFrame, target_col: str = 'aqi') -> pd.DataFrame:
        """Fit and transform in one step."""
        df_clean = self._initial_cleaning(df.copy())
        df_features = self._engineer_features(df_clean)
        
        self.fit(df_features, target_col)
        return self.transform(df, target_col)
    
    def _initial_cleaning(self, df: pd.DataFrame) -> pd.DataFrame:
        """Perform initial data cleaning."""
        # Convert timestamp to datetime if needed
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Remove duplicates
        initial_len = len(df)
        df = df.drop_duplicates()
        if len(df) < initial_len:
            logger.info(f"Removed {initial_len - len(df)} duplicate rows")
        
        # Handle negative values in pollutant columns
        pollutant_cols = ['aqi', 'pm25', 'pm10', 'o3', 'no2', 'so2', 'co']
        for col in pollutant_cols:
            if col in df.columns:
                df.loc[df[col] < 0, col] = np.nan
        
        return df
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create additional features from existing data."""
        df = df.copy()
        
        # Time-based features
        if 'timestamp' in df.columns:
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['month'] = df['timestamp'].dt.month
            df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
            
            # Cyclical encoding for hour
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
            
            # Cyclical encoding for day of week
            df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
            
            # Cyclical encoding for month
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Rolling statistics (if sorted by time)
        if 'aqi' in df.columns and len(df) > 24:
            df['aqi_rolling_mean_24h'] = df['aqi'].rolling(window=24, min_periods=1).mean()
            df['aqi_rolling_std_24h'] = df['aqi'].rolling(window=24, min_periods=1).std()
            df['aqi_rolling_max_24h'] = df['aqi'].rolling(window=24, min_periods=1).max()
            df['aqi_rolling_min_24h'] = df['aqi'].rolling(window=24, min_periods=1).min()
        
        # Lag features
        if 'aqi' in df.columns:
            for lag in [1, 6, 12, 24]:
                df[f'aqi_lag_{lag}h'] = df['aqi'].shift(lag)
        
        # Pollutant ratios
        if 'pm25' in df.columns and 'pm10' in df.columns:
            df['pm25_pm10_ratio'] = df['pm25'] / (df['pm10'] + 1e-6)
        
        return df
    
    def handle_outliers(
        self, 
        df: pd.DataFrame, 
        columns: List[str], 
        method: str = 'iqr',
        threshold: float = 1.5
    ) -> pd.DataFrame:
        """
        Handle outliers in specified columns.
        
        Args:
            df: Input DataFrame
            columns: Columns to check for outliers
            method: Method for outlier detection ('iqr', 'zscore', 'clip')
            threshold: Threshold for outlier detection
            
        Returns:
            DataFrame with outliers handled
        """
        df = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                df[col] = df[col].clip(lower_bound, upper_bound)
                
            elif method == 'zscore':
                mean = df[col].mean()
                std = df[col].std()
                z_scores = np.abs((df[col] - mean) / std)
                df.loc[z_scores > threshold, col] = np.nan
                
            elif method == 'clip':
                lower = df[col].quantile(0.01)
                upper = df[col].quantile(0.99)
                df[col] = df[col].clip(lower, upper)
        
        return df
    
    def create_sequences(
        self, 
        df: pd.DataFrame, 
        sequence_length: int,
        target_col: str = 'aqi',
        feature_cols: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for time series models (LSTM, etc.).
        
        Args:
            df: Input DataFrame
            sequence_length: Length of input sequences
            target_col: Target column name
            feature_cols: Feature columns (if None, use all numeric)
            
        Returns:
            Tuple of (X sequences, y targets)
        """
        if feature_cols is None:
            feature_cols = self.feature_columns or df.select_dtypes(include=[np.number]).columns.tolist()
            feature_cols = [c for c in feature_cols if c != target_col]
        
        data = df[feature_cols].values
        target = df[target_col].values
        
        X, y = [], []
        for i in range(len(data) - sequence_length):
            X.append(data[i:i + sequence_length])
            y.append(target[i + sequence_length])
        
        return np.array(X), np.array(y)
    
    def get_feature_names(self) -> List[str]:
        """Return list of feature column names."""
        return self.feature_columns or []


def preprocess_pipeline(
    df: pd.DataFrame,
    target_col: str = 'aqi',
    scaling_method: str = 'standard',
    handle_outliers_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, AirQualityPreprocessor]:
    """
    Complete preprocessing pipeline.
    
    Args:
        df: Input DataFrame
        target_col: Target column name
        scaling_method: Scaling method to use
        handle_outliers_cols: Columns to handle outliers for
        
    Returns:
        Tuple of (processed DataFrame, fitted preprocessor)
    """
    preprocessor = AirQualityPreprocessor(scaling_method=scaling_method)
    
    # Handle outliers if specified
    if handle_outliers_cols:
        df = preprocessor.handle_outliers(df, handle_outliers_cols)
    
    # Fit and transform
    processed_df = preprocessor.fit_transform(df, target_col)
    
    return processed_df, preprocessor


if __name__ == "__main__":
    # Example usage
    from data_loader import get_data_loader
    from datetime import timedelta
    
    loader = get_data_loader(use_mock=True)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=7)
    
    df = loader.fetch_historical_data("Delhi", start_date, end_date)
    print(f"Original data shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    # Process data
    processed_df, preprocessor = preprocess_pipeline(
        df, 
        target_col='aqi',
        handle_outliers_cols=['pm25', 'pm10']
    )
    
    print(f"\nProcessed data shape: {processed_df.shape}")
    print(f"Feature columns: {preprocessor.get_feature_names()}")
