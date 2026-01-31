"""
XGBoost Forecasting Model for AeroGuard
Production-ready air quality prediction with 6-hour forecast horizon.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
from typing import Dict, List, Optional, Tuple
import pickle
from pathlib import Path
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class XGBoostForecaster:
    """
    Production-ready XGBoost model for PM2.5 forecasting.
    Predicts 6 hours ahead with confidence intervals.
    """
    
    # Fixed hyperparameters - no tuning needed
    DEFAULT_PARAMS = {
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'objective': 'reg:squarederror',
        'random_state': 42,
        'n_jobs': -1
    }
    
    FEATURE_COLUMNS = [
        'hour', 'day_of_week', 'is_weekend', 'is_rush_hour',
        'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_6h',
        'pm25_rolling_mean_6h', 'pm25_diff_1h'
    ]
    
    OPTIONAL_FEATURES = ['temperature', 'humidity', 'wind_speed', 'wind_direction']
    
    def __init__(self, params: Optional[Dict] = None):
        """
        Initialize the forecaster.
        
        Args:
            params: Optional custom XGBoost parameters (uses defaults if None)
        """
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.model = None
        self.feature_names = None
        self.is_trained = False
        self.training_metrics = {}
    
    def _get_available_features(self, df: pd.DataFrame) -> List[str]:
        """Get list of available features from DataFrame."""
        available = []
        for col in self.FEATURE_COLUMNS:
            if col in df.columns:
                available.append(col)
        for col in self.OPTIONAL_FEATURES:
            if col in df.columns:
                available.append(col)
        return available
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict:
        """
        Train the XGBoost model.
        
        Args:
            X_train: Training features DataFrame
            y_train: Training target Series
            
        Returns:
            Dictionary with training metrics
        """
        start_time = datetime.now()
        logger.info(f"Training XGBoost model with {len(X_train)} samples...")
        
        # Get available features
        self.feature_names = self._get_available_features(X_train)
        X = X_train[self.feature_names].copy()
        
        # Handle any remaining NaN
        X = X.fillna(X.mean())
        
        # Create and train model
        self.model = xgb.XGBRegressor(**self.params)
        self.model.fit(X, y_train)
        
        self.is_trained = True
        
        # Calculate training metrics
        train_pred = self.model.predict(X)
        self.training_metrics = {
            'rmse': np.sqrt(mean_squared_error(y_train, train_pred)),
            'mae': mean_absolute_error(y_train, train_pred),
            'samples': len(X_train),
            'features': len(self.feature_names),
            'training_time': str(datetime.now() - start_time)
        }
        
        logger.info(f"Training complete! RMSE: {self.training_metrics['rmse']:.2f}, MAE: {self.training_metrics['mae']:.2f}")
        
        return self.training_metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on input data.
        
        Args:
            X: Features DataFrame
            
        Returns:
            Array of predictions
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        X_pred = X[self.feature_names].copy()
        X_pred = X_pred.fillna(X_pred.mean())
        
        predictions = self.model.predict(X_pred)
        # Clip to valid PM2.5 range
        return np.clip(predictions, 0, 999)
    
    def predict_next_6_hours(
        self, 
        X_current: pd.DataFrame,
        current_timestamp: Optional[datetime] = None
    ) -> Dict:
        """
        Generate 6-hour ahead forecast.
        
        Args:
            X_current: Current features (single row or last row used)
            current_timestamp: Current time (defaults to now)
            
        Returns:
            Dictionary with timestamps, predictions, and confidence intervals
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        current_timestamp = current_timestamp or datetime.now()
        
        # Get current feature values
        if len(X_current) > 1:
            current_row = X_current.iloc[-1:].copy()
        else:
            current_row = X_current.copy()
        
        predictions = []
        timestamps = []
        
        # Current PM2.5 value (from lag feature)
        current_pm25 = current_row['pm25_lag_1h'].values[0] if 'pm25_lag_1h' in current_row.columns else 50
        
        # Generate predictions for each hour
        for h in range(1, 7):
            future_time = current_timestamp + timedelta(hours=h)
            timestamps.append(future_time)
            
            # Update time-based features for future hour
            future_row = current_row.copy()
            future_row['hour'] = future_time.hour
            future_row['day_of_week'] = future_time.weekday()
            future_row['is_weekend'] = 1 if future_time.weekday() >= 5 else 0
            future_row['is_rush_hour'] = 1 if (7 <= future_time.hour <= 9) or (17 <= future_time.hour <= 20) else 0
            
            # Update lag features based on previous predictions
            if h == 1:
                future_row['pm25_lag_1h'] = current_pm25
            elif predictions:
                future_row['pm25_lag_1h'] = predictions[-1]
            
            if h <= 3 and 'pm25_lag_3h' in future_row.columns:
                future_row['pm25_lag_3h'] = current_pm25
            elif len(predictions) >= 3:
                future_row['pm25_lag_3h'] = predictions[-3]
            
            # Predict
            pred = self.predict(future_row)[0]
            predictions.append(float(pred))
        
        # Simple confidence intervals (±10%)
        predictions = np.array(predictions)
        confidence_lower = np.clip(predictions * 0.9, 0, 999).tolist()
        confidence_upper = np.clip(predictions * 1.1, 0, 999).tolist()
        
        return {
            'timestamps': timestamps,
            'predictions': predictions.tolist(),
            'confidence_lower': confidence_lower,
            'confidence_upper': confidence_upper,
            'forecast_generated_at': current_timestamp.isoformat()
        }
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(X_test)
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mae = mean_absolute_error(y_test, predictions)
        
        # MAPE (avoid division by zero)
        y_test_safe = np.where(y_test == 0, 1e-10, y_test)
        mape = np.mean(np.abs((y_test - predictions) / y_test_safe)) * 100
        
        metrics = {
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape),
            'samples': len(y_test)
        }
        
        logger.info(f"Evaluation: RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape:.1f}%")
        
        return metrics
    
    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """
        Get feature importance ranking.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature names and importance scores
        """
        if not self.is_trained:
            raise ValueError("Model not trained.")
        
        importance = self.model.feature_importances_
        
        df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        df['importance_pct'] = (df['importance'] / df['importance'].sum() * 100).round(2)
        
        return df.head(top_n).reset_index(drop=True)
    
    def save_model(self, path: str) -> None:
        """Save model to pickle file."""
        if not self.is_trained:
            raise ValueError("No trained model to save.")
        
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'params': self.params,
            'feature_names': self.feature_names,
            'training_metrics': self.training_metrics,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, path: str) -> 'XGBoostForecaster':
        """Load model from pickle file."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        forecaster = cls(params=model_data['params'])
        forecaster.model = model_data['model']
        forecaster.feature_names = model_data['feature_names']
        forecaster.training_metrics = model_data['training_metrics']
        forecaster.is_trained = True
        
        logger.info(f"Model loaded from {path}")
        return forecaster


class PersistenceBaseline:
    """
    Simple persistence baseline model for comparison.
    Predicts: forecast(t+h) = current_value
    """
    
    def __init__(self):
        self.name = "Persistence Baseline"
    
    def predict_next_6_hours(
        self, 
        current_value: float,
        current_timestamp: Optional[datetime] = None
    ) -> Dict:
        """
        Generate 6-hour forecast using persistence (naive) method.
        
        Args:
            current_value: Current PM2.5 value
            current_timestamp: Current time
            
        Returns:
            Forecast dictionary
        """
        current_timestamp = current_timestamp or datetime.now()
        
        timestamps = [current_timestamp + timedelta(hours=h) for h in range(1, 7)]
        predictions = [float(current_value)] * 6
        
        return {
            'timestamps': timestamps,
            'predictions': predictions,
            'confidence_lower': [p * 0.85 for p in predictions],
            'confidence_upper': [p * 1.15 for p in predictions],
            'model': 'persistence_baseline'
        }
    
    def evaluate(self, y_true: np.ndarray, y_pred_persistence: np.ndarray) -> Dict:
        """
        Evaluate persistence baseline.
        
        For fair comparison, y_pred_persistence should be y_true shifted by 1.
        """
        rmse = np.sqrt(mean_squared_error(y_true[1:], y_pred_persistence[:-1]))
        mae = mean_absolute_error(y_true[1:], y_pred_persistence[:-1])
        
        return {
            'rmse': float(rmse),
            'mae': float(mae),
            'model': 'persistence_baseline'
        }


def train_and_evaluate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_column: str = 'pm25'
) -> Tuple[XGBoostForecaster, Dict]:
    """
    Complete training and evaluation pipeline.
    
    Args:
        train_df: Training DataFrame with features
        test_df: Test DataFrame with features
        target_column: Name of target column
        
    Returns:
        Tuple of (trained forecaster, evaluation metrics)
    """
    # Find target column
    target_col = None
    for col in [target_column, 'pm25', 'PM25', 'value', 'value_raw']:
        if col in train_df.columns:
            target_col = col
            break
    
    if target_col is None:
        raise ValueError(f"Target column not found. Available: {train_df.columns.tolist()}")
    
    # Prepare data
    X_train = train_df.drop(columns=[target_col, 'timestamp', 'location', 'city', 'location_id', 'parameter', 'unit'], errors='ignore')
    y_train = train_df[target_col]
    
    X_test = test_df.drop(columns=[target_col, 'timestamp', 'location', 'city', 'location_id', 'parameter', 'unit'], errors='ignore')
    y_test = test_df[target_col]
    
    # Train model
    forecaster = XGBoostForecaster()
    forecaster.train(X_train, y_train)
    
    # Evaluate
    xgb_metrics = forecaster.evaluate(X_test, y_test)
    
    # Compare with baseline
    baseline = PersistenceBaseline()
    baseline_metrics = baseline.evaluate(y_test.values, y_test.values)
    
    results = {
        'xgboost': xgb_metrics,
        'baseline': baseline_metrics,
        'improvement': {
            'rmse_reduction': f"{(1 - xgb_metrics['rmse'] / baseline_metrics['rmse']) * 100:.1f}%",
            'mae_reduction': f"{(1 - xgb_metrics['mae'] / baseline_metrics['mae']) * 100:.1f}%"
        }
    }
    
    print("\n" + "=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)
    print(f"XGBoost:  RMSE={xgb_metrics['rmse']:.2f}, MAE={xgb_metrics['mae']:.2f}")
    print(f"Baseline: RMSE={baseline_metrics['rmse']:.2f}, MAE={baseline_metrics['mae']:.2f}")
    print(f"Improvement: RMSE {results['improvement']['rmse_reduction']}, MAE {results['improvement']['mae_reduction']}")
    print("=" * 50)
    
    return forecaster, results


if __name__ == "__main__":
    # Test the forecaster
    from data_loader import OpenAQDataLoader
    from preprocessing import preprocess_pipeline
    
    print("Testing XGBoost Forecaster")
    print("=" * 50)
    
    # Load and preprocess data
    loader = OpenAQDataLoader(cache_dir="../cache")
    df = loader.fetch_city_measurements(city='Delhi', parameter='pm25', days=30)
    
    processed_df, train_df, test_df, _ = preprocess_pipeline(df)
    
    # Train and evaluate
    forecaster, results = train_and_evaluate(train_df, test_df)
    
    # Show feature importance
    print("\nTop Features:")
    print(forecaster.get_feature_importance())
    
    # Test 6-hour forecast
    print("\n6-Hour Forecast:")
    forecast = forecaster.predict_next_6_hours(test_df.tail(1))
    for t, p, lo, hi in zip(forecast['timestamps'], forecast['predictions'], 
                            forecast['confidence_lower'], forecast['confidence_upper']):
        print(f"  {t.strftime('%H:%M')}: {p:.1f} [{lo:.1f} - {hi:.1f}]")
    
    # Save model
    forecaster.save_model("../models/xgboost_pm25.pkl")
