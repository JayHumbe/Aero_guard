"""
AeroGuard Model Integration
Integrates ML forecasting models with the Streamlit app.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from src.forecasting import XGBoostForecaster, LSTMForecaster, HybridEnsembleForecaster, BaselineForecaster
    MODELS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Forecasting models not available: {e}")
    MODELS_AVAILABLE = False

_model_cache = {}


def create_features_from_historical(df: pd.DataFrame) -> pd.DataFrame:
    """Create features from historical PM2.5 data for forecasting."""
    df = df.copy()
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_rush_hour'] = ((df['hour'].isin([7, 8, 9, 17, 18, 19]))).astype(int)
    
    df['pm25_lag_1h'] = df['pm25'].shift(1)
    df['pm25_lag_3h'] = df['pm25'].shift(3)
    df['pm25_lag_6h'] = df['pm25'].shift(6)
    
    df['pm25_rolling_mean_6h'] = df['pm25'].rolling(window=6, min_periods=1).mean()
    df['pm25_rolling_std_6h'] = df['pm25'].rolling(window=6, min_periods=1).std()
    
    df['pm25_diff_1h'] = df['pm25'].diff(1)
    df['pm25_diff_6h'] = df['pm25'].diff(6)
    
    return df


def generate_ml_forecast(
    historical: pd.DataFrame, 
    hours: int = 6,
    use_ml: bool = False,
    model_type: str = 'xgboost',
    use_cache: bool = True
) -> Tuple[pd.DataFrame, Optional[str]]:
    """
    Generate forecast using ML models or baseline.
    
    Args:
        historical: DataFrame with 'timestamp' and 'pm25' columns
        hours: Number of hours to forecast
        use_ml: Whether to use ML model or baseline
        model_type: 'xgboost', 'lstm', or 'hybrid'
        use_cache: Use cached trained model (faster)
        
    Returns:
        Tuple of (forecast_df, error_message)
    """
    try:
        if not MODELS_AVAILABLE or not use_ml:
            return _baseline_forecast(historical, hours)
        
        df = create_features_from_historical(historical)
        df = df.dropna()
        
        if len(df) < 24:
            logger.warning("Insufficient data, using baseline")
            return _baseline_forecast(historical, hours)
        
        if model_type == 'hybrid':
            if use_cache and 'hybrid' in _model_cache:
                forecaster = _model_cache['hybrid']
            else:
                forecaster = HybridEnsembleForecaster(lstm_weight=0.6)
                forecaster.train(df, epochs=20, verbose=0)
                if use_cache:
                    _model_cache['hybrid'] = forecaster
            result = forecaster.predict_next_6_hours(df)
            return pd.DataFrame({
                'timestamp': result['timestamps'],
                'pm25': result['predictions'],
                'lower_ci': result['confidence_lower'],
                'upper_ci': result['confidence_upper']
            }), None
        
        if model_type == 'lstm':
            forecaster = LSTMForecaster(architecture='simple')
            X, y = forecaster.prepare_data(df)
            split = int(len(X) * 0.8)
            forecaster.train(X[:split], y[:split], epochs=20, verbose=0)
            result = forecaster.predict_next_6_hours(df)
            return pd.DataFrame({
                'timestamp': result['timestamps'],
                'pm25': result['predictions'],
                'lower_ci': result['confidence_lower'],
                'upper_ci': result['confidence_upper']
            }), None
        
        # XGBoost
        if use_cache and 'xgboost' in _model_cache:
            forecaster = _model_cache['xgboost']
        else:
            feature_cols = [
                'hour', 'day_of_week', 'is_weekend', 'is_rush_hour',
                'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_6h',
                'pm25_rolling_mean_6h', 'pm25_diff_1h'
            ]
            
            train_size = int(len(df) * 0.8)
            X_train = df[feature_cols].iloc[:train_size]
            y_train = df['pm25'].iloc[:train_size]
            
            forecaster = XGBoostForecaster()
            forecaster.train(X_train, y_train)
            if use_cache:
                _model_cache['xgboost'] = forecaster
        
        forecast_data = []
        last_timestamp = historical['timestamp'].max()
        last_values = historical['pm25'].tail(24).values
        
        for h in range(1, hours + 1):
            future_time = last_timestamp + timedelta(hours=h)
            
            hour = future_time.hour
            dow = future_time.dayofweek
            is_weekend = 1 if dow >= 5 else 0
            is_rush = 1 if hour in [7, 8, 9, 17, 18, 19] else 0
            
            lag_1h = last_values[-1] if len(last_values) >= 1 else historical['pm25'].mean()
            lag_3h = last_values[-3] if len(last_values) >= 3 else historical['pm25'].mean()
            lag_6h = last_values[-6] if len(last_values) >= 6 else historical['pm25'].mean()
            
            rolling_mean = np.mean(last_values[-6:]) if len(last_values) >= 6 else historical['pm25'].mean()
            diff_1h = last_values[-1] - last_values[-2] if len(last_values) >= 2 else 0
            
            X_pred = pd.DataFrame({
                'hour': [hour],
                'day_of_week': [dow],
                'is_weekend': [is_weekend],
                'is_rush_hour': [is_rush],
                'pm25_lag_1h': [lag_1h],
                'pm25_lag_3h': [lag_3h],
                'pm25_lag_6h': [lag_6h],
                'pm25_rolling_mean_6h': [rolling_mean],
                'pm25_diff_1h': [diff_1h]
            })
            
            pred_pm25 = forecaster.predict(X_pred)[0]
            pred_pm25 = max(0, pred_pm25)
            
            lower_ci = max(0, pred_pm25 * 0.8)
            upper_ci = pred_pm25 * 1.2
            
            forecast_data.append({
                'timestamp': future_time,
                'pm25': pred_pm25,
                'lower_ci': lower_ci,
                'upper_ci': upper_ci
            })
            
            last_values = np.append(last_values[1:], pred_pm25)
        
        return pd.DataFrame(forecast_data), None
        
    except Exception as e:
        logger.error(f"ML forecast failed: {e}. Using baseline.")
        return _baseline_forecast(historical, hours)


def _baseline_forecast(historical: pd.DataFrame, hours: int) -> Tuple[pd.DataFrame, Optional[str]]:
    """Simple baseline forecast using persistence + trend."""
    try:
        last_timestamp = historical['timestamp'].max()
        last_value = historical['pm25'].iloc[-1]
        
        if len(historical) >= 6:
            recent_values = historical['pm25'].tail(6).values
            trend = (recent_values[-1] - recent_values[0]) / 6
        else:
            trend = 0
        
        forecast_data = []
        for h in range(1, hours + 1):
            future_time = last_timestamp + timedelta(hours=h)
            pred_pm25 = max(5, last_value + trend * h * 0.5)
            
            lower_ci = max(0, pred_pm25 * 0.7)
            upper_ci = pred_pm25 * 1.3
            
            forecast_data.append({
                'timestamp': future_time,
                'pm25': pred_pm25,
                'lower_ci': lower_ci,
                'upper_ci': upper_ci
            })
        
        return pd.DataFrame(forecast_data), None
    except Exception as e:
        return pd.DataFrame(), str(e)
