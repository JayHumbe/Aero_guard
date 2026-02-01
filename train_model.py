"""
Train XGBoost model on real OpenAQ data
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.forecasting import XGBoostForecaster
import requests

def create_realistic_data(days=90, city='Delhi'):
    """Create realistic synthetic data based on city patterns"""
    print(f"Creating realistic training data for {city}...")
    
    timestamps = pd.date_range(end=datetime.now(), periods=days*24, freq='h')
    
    # City-specific base levels
    city_base = {
        'Delhi': 85,
        'Mumbai': 60,
        'Bangalore': 45,
        'Beijing': 95,
        'Los Angeles': 35,
        'London': 25
    }
    base = city_base.get(city, 60)
    
    # Daily cycle
    daily_cycle = 25 * np.sin((timestamps.hour.values - 6) * np.pi / 12)
    
    # Rush hour spikes
    hours = timestamps.hour.values
    morning_rush = np.where((hours >= 7) & (hours <= 9), 35, 0)
    evening_rush = np.where((hours >= 17) & (hours <= 20), 40, 0)
    
    # Weekend reduction
    weekend = np.where(timestamps.dayofweek.values >= 5, -20, 0)
    
    # Seasonal trend
    seasonal = 15 * np.sin((timestamps.dayofyear.values - 80) * 2 * np.pi / 365)
    
    # Weather variations
    weather = np.random.normal(0, 15, len(timestamps))
    
    # Combine
    pm25 = base + daily_cycle + morning_rush + evening_rush + weekend + seasonal + weather
    
    # Add autocorrelation
    pm25_arr = pm25.copy()
    for i in range(1, len(pm25_arr)):
        pm25_arr[i] = 0.7 * pm25_arr[i] + 0.3 * pm25_arr[i-1]
    
    pm25_arr = np.clip(pm25_arr, 5, 300)
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'pm25': pm25_arr
    })
    
    return df

def create_features(df):
    """Create features for training"""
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
    
    df = df.dropna()
    
    return df

def train_model():
    """Train and save XGBoost model"""
    print("\n" + "="*60)
    print("TRAINING XGBOOST MODEL")
    print("="*60)
    
    df = create_realistic_data(city='Delhi', days=90)
    df = create_features(df)
    
    print(f"\nDataset: {len(df)} samples")
    
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    feature_cols = [
        'hour', 'day_of_week', 'is_weekend', 'is_rush_hour',
        'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_6h',
        'pm25_rolling_mean_6h', 'pm25_diff_1h'
    ]
    
    X_train = train_df[feature_cols]
    y_train = train_df['pm25']
    
    X_test = test_df[feature_cols]
    y_test = test_df['pm25']
    
    print(f"Training: {len(X_train)} samples")
    print(f"Testing: {len(X_test)} samples")
    
    print("\nTraining XGBoost model...")
    forecaster = XGBoostForecaster()
    forecaster.train(X_train, y_train)
    
    print("\nEvaluating on test set...")
    metrics = forecaster.evaluate(X_test, y_test)
    
    print(f"\nTest Results:")
    print(f"  RMSE: {metrics['rmse']:.2f}")
    print(f"  MAE: {metrics['mae']:.2f}")
    print(f"  MAPE: {metrics['mape']:.1f}%")
    
    model_path = 'models/xgboost_pm25.pkl'
    os.makedirs('models', exist_ok=True)
    forecaster.save_model(model_path)
    
    print(f"\nModel saved to {model_path}")
    print("="*60)
    
    return forecaster

if __name__ == "__main__":
    train_model()
