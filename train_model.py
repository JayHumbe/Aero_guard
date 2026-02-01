"""
Train XGBoost model for PM2.5 forecasting
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.forecasting import XGBoostForecaster
import requests

def fetch_training_data(city='Delhi', days=30):
    """Fetch data from OpenAQ for training"""
    print(f"Fetching {days} days of data for {city}...")
    
    # Fetch from OpenAQ
    url = "https://api.openaq.org/v2/measurements"
    params = {
        'city': city,
        'parameter': 'pm25',
        'limit': 10000,
        'order_by': 'datetime',
        'sort': 'desc'
    }
    
    response = requests.get(url, params=params, timeout=30)
    data = response.json()
    
    if not data.get('results'):
        print("No data from OpenAQ, using synthetic data...")
        return create_synthetic_data(days)
    
    # Convert to DataFrame
    records = []
    for r in data['results']:
        records.append({
            'timestamp': pd.to_datetime(r['date']['utc']),
            'pm25': r['value']
        })
    
    df = pd.DataFrame(records)
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"Fetched {len(df)} measurements")
    return df

def create_synthetic_data(days=30):
    """Create synthetic training data"""
    print("Creating synthetic training data...")
    
    timestamps = pd.date_range(end=datetime.now(), periods=days*24, freq='H')
    
    # Base pattern with daily cycle
    base = 50
    daily_pattern = 20 * np.sin(np.arange(len(timestamps)) * 2 * np.pi / 24)
    
    # Rush hour spikes
    hours = timestamps.hour
    rush_hour = np.where((hours >= 7) & (hours <= 9) | (hours >= 17) & (hours <= 20), 30, 0)
    
    # Weekend reduction
    weekend = np.where(timestamps.dayofweek >= 5, -15, 0)
    
    # Random noise
    noise = np.random.normal(0, 10, len(timestamps))
    
    pm25 = base + daily_pattern + rush_hour + weekend + noise
    pm25 = np.clip(pm25, 5, 200)
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'pm25': pm25
    })
    
    return df

def create_features(df):
    """Create features for training"""
    df = df.copy()
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Time features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    df['is_rush_hour'] = ((df['hour'].isin([7, 8, 9, 17, 18, 19]))).astype(int)
    
    # Lag features
    df['pm25_lag_1h'] = df['pm25'].shift(1)
    df['pm25_lag_3h'] = df['pm25'].shift(3)
    df['pm25_lag_6h'] = df['pm25'].shift(6)
    
    # Rolling features
    df['pm25_rolling_mean_6h'] = df['pm25'].rolling(window=6, min_periods=1).mean()
    df['pm25_rolling_std_6h'] = df['pm25'].rolling(window=6, min_periods=1).std()
    
    # Diff features
    df['pm25_diff_1h'] = df['pm25'].diff(1)
    df['pm25_diff_6h'] = df['pm25'].diff(6)
    
    # Drop NaN
    df = df.dropna()
    
    return df

def train_model():
    """Train and save XGBoost model"""
    print("\n" + "="*60)
    print("TRAINING XGBOOST MODEL FOR PM2.5 FORECASTING")
    print("="*60)
    
    # Fetch data
    df = fetch_training_data(city='Delhi', days=30)
    
    # Create features
    df = create_features(df)
    
    print(f"\nDataset: {len(df)} samples with features")
    
    # Split train/test
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    # Prepare data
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
    
    # Train model
    print("\nTraining XGBoost model...")
    forecaster = XGBoostForecaster()
    forecaster.train(X_train, y_train)
    
    # Evaluate
    print("\nEvaluating on test set...")
    metrics = forecaster.evaluate(X_test, y_test)
    
    print(f"\nTest Results:")
    print(f"  RMSE: {metrics['rmse']:.2f}")
    print(f"  MAE: {metrics['mae']:.2f}")
    print(f"  MAPE: {metrics['mape']:.1f}%")
    
    # Save model
    model_path = 'models/xgboost_pm25.pkl'
    os.makedirs('models', exist_ok=True)
    forecaster.save_model(model_path)
    
    print(f"\n✅ Model saved to {model_path}")
    print("="*60)
    
    return forecaster

if __name__ == "__main__":
    train_model()
