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


# =============================================================================
# BASELINE FORECASTING MODELS
# =============================================================================

class BaselineModel:
    """Base class for all baseline models."""
    
    def __init__(self, name: str):
        self.name = name
        self.is_fitted = False
        self.train_data = None
    
    def fit(self, train_data: pd.Series) -> 'BaselineModel':
        """Fit the model to training data."""
        self.train_data = train_data.values if isinstance(train_data, pd.Series) else train_data
        self.is_fitted = True
        return self
    
    def predict(self, n_hours: int = 6) -> np.ndarray:
        """Generate n-hour ahead forecast."""
        raise NotImplementedError
    
    def evaluate(self, test_data: pd.Series) -> Dict:
        """Evaluate model on test data."""
        y_true = test_data.values if isinstance(test_data, pd.Series) else test_data
        y_pred = self._generate_aligned_predictions(len(y_true))
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        # MAPE (avoid division by zero)
        y_safe = np.where(y_true == 0, 1e-10, y_true)
        mape = np.mean(np.abs((y_true - y_pred) / y_safe)) * 100
        
        return {
            'model': self.name,
            'rmse': round(float(rmse), 4),
            'mae': round(float(mae), 4),
            'mape': round(float(mape), 2),
            'samples': len(y_true)
        }
    
    def _generate_aligned_predictions(self, n: int) -> np.ndarray:
        """Generate predictions aligned with test data length."""
        raise NotImplementedError
    
    def plot_forecast(self, actual: np.ndarray, predicted: np.ndarray, 
                      timestamps: Optional[List] = None, save_path: Optional[str] = None):
        """Plot actual vs predicted values."""
        try:
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(12, 5))
            
            x = timestamps if timestamps is not None else range(len(actual))
            
            ax.plot(x, actual, label='Actual', color='#3498db', linewidth=2)
            ax.plot(x, predicted, label=f'{self.name}', color='#e74c3c', linewidth=2, linestyle='--')
            
            ax.set_xlabel('Time')
            ax.set_ylabel('PM2.5 (µg/m³)')
            ax.set_title(f'{self.name} - Forecast vs Actual')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
            plt.close()
            return fig
        except ImportError:
            logger.warning("matplotlib not available for plotting")
            return None


class PersistenceModel(BaselineModel):
    """
    Persistence (Naive) Model.
    Forecast: PM2.5(t+h) = PM2.5(t) for all h
    The simplest baseline - predicts current value for all future hours.
    """
    
    def __init__(self):
        super().__init__("Persistence")
    
    def predict(self, n_hours: int = 6) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        current_value = self.train_data[-1]
        return np.full(n_hours, current_value)
    
    def _generate_aligned_predictions(self, n: int) -> np.ndarray:
        # Persistence: predict previous value for each timestep
        if len(self.train_data) >= n:
            # Use last n values from training shifted by 1
            combined = np.concatenate([self.train_data, np.zeros(n)])
            return combined[len(self.train_data)-1:len(self.train_data)-1+n]
        else:
            return np.full(n, self.train_data[-1])
    
    def predict_next_6_hours(self, current_value: float, 
                             current_timestamp: Optional[datetime] = None) -> Dict:
        current_timestamp = current_timestamp or datetime.now()
        
        timestamps = [current_timestamp + timedelta(hours=h) for h in range(1, 7)]
        predictions = [float(current_value)] * 6
        
        return {
            'timestamps': timestamps,
            'predictions': predictions,
            'confidence_lower': [p * 0.85 for p in predictions],
            'confidence_upper': [p * 1.15 for p in predictions],
            'model': self.name
        }


class MovingAverageModel(BaselineModel):
    """
    Moving Average Model.
    Forecast: PM2.5(t+h) = mean(PM2.5[t-window:t])
    Uses last 24 hours by default for hourly data.
    """
    
    def __init__(self, window: int = 24):
        super().__init__("Moving Average")
        self.window = window
    
    def predict(self, n_hours: int = 6) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Use last 'window' observations
        lookback = min(self.window, len(self.train_data))
        avg = np.mean(self.train_data[-lookback:])
        
        return np.full(n_hours, avg)
    
    def _generate_aligned_predictions(self, n: int) -> np.ndarray:
        predictions = []
        
        for i in range(n):
            idx = len(self.train_data) + i
            # Rolling window average
            if idx >= self.window:
                start_idx = max(0, len(self.train_data) - self.window + i)
                end_idx = len(self.train_data) + i
                
                if start_idx < len(self.train_data):
                    window_data = self.train_data[start_idx:len(self.train_data)]
                    # Append previous predictions
                    if predictions:
                        window_data = np.concatenate([window_data, predictions[-min(i, self.window):]])
                    pred = np.mean(window_data[-self.window:])
                else:
                    pred = np.mean(predictions[-self.window:]) if predictions else self.train_data[-1]
            else:
                pred = np.mean(self.train_data[-self.window:])
            
            predictions.append(pred)
        
        return np.array(predictions)
    
    def predict_next_6_hours(self, history: np.ndarray, 
                             current_timestamp: Optional[datetime] = None) -> Dict:
        current_timestamp = current_timestamp or datetime.now()
        
        lookback = min(self.window, len(history))
        avg = float(np.mean(history[-lookback:]))
        
        timestamps = [current_timestamp + timedelta(hours=h) for h in range(1, 7)]
        predictions = [avg] * 6
        
        return {
            'timestamps': timestamps,
            'predictions': predictions,
            'confidence_lower': [p * 0.8 for p in predictions],
            'confidence_upper': [p * 1.2 for p in predictions],
            'model': self.name
        }


class NaiveSeasonalModel(BaselineModel):
    """
    Naive Seasonal Model.
    Forecast: PM2.5(t+h) = PM2.5(t-period+h)
    Uses yesterday same time (period=24 for hourly data).
    """
    
    def __init__(self, period: int = 24):
        super().__init__("Naive Seasonal")
        self.period = period
    
    def predict(self, n_hours: int = 6) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        predictions = []
        for h in range(1, n_hours + 1):
            # Get value from same time yesterday
            idx = len(self.train_data) - self.period + h
            if 0 <= idx < len(self.train_data):
                predictions.append(self.train_data[idx])
            else:
                predictions.append(self.train_data[-1])
        
        return np.array(predictions)
    
    def _generate_aligned_predictions(self, n: int) -> np.ndarray:
        predictions = []
        
        for i in range(n):
            # Use value from one period ago
            idx = len(self.train_data) - self.period + i
            if 0 <= idx < len(self.train_data):
                predictions.append(self.train_data[idx])
            elif predictions and i >= self.period:
                predictions.append(predictions[i - self.period])
            else:
                predictions.append(self.train_data[-1])
        
        return np.array(predictions)
    
    def predict_next_6_hours(self, history: np.ndarray, 
                             current_timestamp: Optional[datetime] = None) -> Dict:
        current_timestamp = current_timestamp or datetime.now()
        
        timestamps = []
        predictions = []
        
        for h in range(1, 7):
            timestamps.append(current_timestamp + timedelta(hours=h))
            idx = len(history) - self.period + h
            if 0 <= idx < len(history):
                predictions.append(float(history[idx]))
            else:
                predictions.append(float(history[-1]))
        
        return {
            'timestamps': timestamps,
            'predictions': predictions,
            'confidence_lower': [p * 0.85 for p in predictions],
            'confidence_upper': [p * 1.15 for p in predictions],
            'model': self.name
        }


class ExponentialSmoothingModel(BaselineModel):
    """
    Exponential Smoothing Model (Holt-Winters).
    Uses triple exponential smoothing with daily seasonality.
    Seasonal period = 24 for hourly data.
    """
    
    def __init__(self, alpha: float = 0.3, beta: float = 0.1, gamma: float = 0.1, 
                 seasonal_period: int = 24):
        super().__init__("Exponential Smoothing")
        self.alpha = alpha  # Level smoothing
        self.beta = beta    # Trend smoothing
        self.gamma = gamma  # Seasonal smoothing
        self.seasonal_period = seasonal_period
        self.level = None
        self.trend = None
        self.seasonals = None
    
    def fit(self, train_data: pd.Series) -> 'ExponentialSmoothingModel':
        data = train_data.values if isinstance(train_data, pd.Series) else train_data
        self.train_data = data
        
        n = len(data)
        m = self.seasonal_period
        
        # Initialize level and trend
        if n >= m:
            self.level = np.mean(data[:m])
            self.trend = (np.mean(data[m:2*m]) - np.mean(data[:m])) / m if n >= 2*m else 0
        else:
            self.level = np.mean(data)
            self.trend = 0
        
        # Initialize seasonal components
        if n >= m:
            self.seasonals = [data[i] - self.level for i in range(m)]
        else:
            self.seasonals = [0] * m
        
        # Fit the model
        for i in range(m, n):
            old_level = self.level
            season_idx = i % m
            
            # Update level
            self.level = self.alpha * (data[i] - self.seasonals[season_idx]) + \
                         (1 - self.alpha) * (old_level + self.trend)
            
            # Update trend
            self.trend = self.beta * (self.level - old_level) + \
                         (1 - self.beta) * self.trend
            
            # Update seasonal
            self.seasonals[season_idx] = self.gamma * (data[i] - old_level - self.trend) + \
                                          (1 - self.gamma) * self.seasonals[season_idx]
        
        self.is_fitted = True
        return self
    
    def predict(self, n_hours: int = 6) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        predictions = []
        m = self.seasonal_period
        
        for h in range(1, n_hours + 1):
            season_idx = (len(self.train_data) + h) % m
            pred = self.level + h * self.trend + self.seasonals[season_idx]
            predictions.append(max(0, pred))  # PM2.5 cannot be negative
        
        return np.array(predictions)
    
    def _generate_aligned_predictions(self, n: int) -> np.ndarray:
        predictions = []
        m = self.seasonal_period
        
        for i in range(n):
            season_idx = (len(self.train_data) + i) % m
            pred = self.level + (i + 1) * self.trend + self.seasonals[season_idx]
            predictions.append(max(0, pred))
        
        return np.array(predictions)
    
    def predict_next_6_hours(self, current_timestamp: Optional[datetime] = None) -> Dict:
        current_timestamp = current_timestamp or datetime.now()
        
        predictions = self.predict(6).tolist()
        timestamps = [current_timestamp + timedelta(hours=h) for h in range(1, 7)]
        
        return {
            'timestamps': timestamps,
            'predictions': predictions,
            'confidence_lower': [p * 0.8 for p in predictions],
            'confidence_upper': [p * 1.2 for p in predictions],
            'model': self.name
        }


class BaselineForecaster:
    """
    Comprehensive baseline forecaster for OpenAQ hourly data.
    Implements multiple baseline models for comparison with advanced models.
    """
    
    def __init__(self):
        self.models = {
            'persistence': PersistenceModel(),
            'moving_average': MovingAverageModel(window=24),
            'naive_seasonal': NaiveSeasonalModel(period=24),
            'exponential_smoothing': ExponentialSmoothingModel(seasonal_period=24)
        }
        self.results = {}
        self.train_data = None
        self.test_data = None
    
    def fit(self, train_data: pd.Series) -> 'BaselineForecaster':
        """Fit all baseline models to training data."""
        self.train_data = train_data
        
        for name, model in self.models.items():
            logger.info(f"Fitting {name} model...")
            model.fit(train_data)
        
        return self
    
    def predict(self, n_hours: int = 6) -> Dict[str, np.ndarray]:
        """Generate predictions from all models."""
        predictions = {}
        
        for name, model in self.models.items():
            predictions[name] = model.predict(n_hours)
        
        return predictions
    
    def evaluate(self, test_data: pd.Series) -> pd.DataFrame:
        """Evaluate all models on test data and return comparison DataFrame."""
        self.test_data = test_data
        results = []
        
        for name, model in self.models.items():
            logger.info(f"Evaluating {name} model...")
            metrics = model.evaluate(test_data)
            results.append(metrics)
            self.results[name] = metrics
        
        return pd.DataFrame(results).sort_values('rmse')
    
    def plot_all_forecasts(self, test_data: pd.Series, save_dir: Optional[str] = None):
        """Plot forecasts from all models."""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            axes = axes.flatten()
            
            y_true = test_data.values if isinstance(test_data, pd.Series) else test_data
            x = range(min(100, len(y_true)))  # Plot first 100 points for clarity
            y_true_plot = y_true[:len(x)]
            
            for i, (name, model) in enumerate(self.models.items()):
                ax = axes[i]
                y_pred = model._generate_aligned_predictions(len(y_true))[:len(x)]
                
                ax.plot(x, y_true_plot, label='Actual', color='#3498db', linewidth=2, alpha=0.8)
                ax.plot(x, y_pred, label=f'{model.name}', color='#e74c3c', linewidth=2, linestyle='--')
                
                metrics = self.results.get(name, {})
                rmse = metrics.get('rmse', 'N/A')
                mae = metrics.get('mae', 'N/A')
                
                ax.set_title(f'{model.name}\nRMSE: {rmse}, MAE: {mae}')
                ax.set_xlabel('Hours')
                ax.set_ylabel('PM2.5 (µg/m³)')
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_dir:
                Path(save_dir).mkdir(parents=True, exist_ok=True)
                plt.savefig(Path(save_dir) / 'baseline_comparison.png', dpi=150, bbox_inches='tight')
            
            plt.close()
            return fig
        except ImportError:
            logger.warning("matplotlib not available")
            return None
    
    def save_results(self, path: str = 'models/baseline_results.json'):
        """Save baseline results to JSON."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        results_with_meta = {
            'generated_at': datetime.now().isoformat(),
            'models': self.results,
            'best_model': min(self.results.items(), key=lambda x: x[1]['rmse'])[0] if self.results else None,
            'train_samples': len(self.train_data) if self.train_data is not None else 0,
            'test_samples': len(self.test_data) if self.test_data is not None else 0
        }
        
        import json
        with open(filepath, 'w') as f:
            json.dump(results_with_meta, f, indent=2, default=str)
        
        logger.info(f"Baseline results saved to {filepath}")
        return filepath


def compare_baselines(train_data: pd.Series, test_data: pd.Series, 
                     save_dir: Optional[str] = 'models') -> pd.DataFrame:
    """
    Compare all baseline models and generate visualizations.
    
    Args:
        train_data: Training data (PM2.5 time series)
        test_data: Test data for evaluation
        save_dir: Directory to save results and plots
        
    Returns:
        DataFrame with metrics for all baselines
    """
    print("\n" + "=" * 60)
    print("  BASELINE MODEL COMPARISON")
    print("=" * 60)
    
    # Initialize and fit
    forecaster = BaselineForecaster()
    forecaster.fit(train_data)
    
    # Evaluate
    results_df = forecaster.evaluate(test_data)
    
    # Print results
    print("\n📊 Results (sorted by RMSE):")
    print("-" * 50)
    for _, row in results_df.iterrows():
        print(f"  {row['model']:25} | RMSE: {row['rmse']:8.2f} | MAE: {row['mae']:8.2f} | MAPE: {row['mape']:6.1f}%")
    
    print("-" * 50)
    best = results_df.iloc[0]
    print(f"  🏆 Best Baseline: {best['model']} (RMSE: {best['rmse']:.2f})")
    print("=" * 60)
    
    # Save results and plots
    if save_dir:
        forecaster.plot_all_forecasts(test_data, save_dir)
        forecaster.save_results(f'{save_dir}/baseline_results.json')
    
    return results_df


# Legacy alias for backward compatibility
class PersistenceBaseline(PersistenceModel):
    """Legacy alias for PersistenceModel."""
    pass


# =============================================================================
# SARIMA FORECASTING MODEL
# =============================================================================

class SARIMAForecaster:
    """
    Seasonal ARIMA (SARIMA) forecaster for OpenAQ hourly air quality data.
    
    SARIMA models are statistical time series models that combine:
    - AR (AutoRegressive): Uses past values to predict future values
    - I (Integrated): Differencing to make data stationary
    - MA (Moving Average): Uses past forecast errors
    - S (Seasonal): Captures repeating patterns (e.g., daily cycles)
    
    Model notation: SARIMA(p,d,q)(P,D,Q,m)
    - p: Order of AR component
    - d: Order of differencing
    - q: Order of MA component
    - P: Seasonal AR order
    - D: Seasonal differencing order
    - Q: Seasonal MA order
    - m: Seasonal period (24 for hourly data with daily pattern)
    
    This implementation uses pmdarima's auto_arima for automatic parameter selection
    and supports exogenous variables like weather data.
    """
    
    def __init__(self, seasonal_period: int = 24):
        """
        Initialize SARIMA forecaster.
        
        Args:
            seasonal_period: Number of observations per seasonal cycle.
                            Default is 24 for hourly data with daily seasonality.
        """
        self.seasonal_period = seasonal_period
        self.model = None
        self.model_summary = None
        self.is_fitted = False
        self.order = None
        self.seasonal_order = None
        self.train_data = None
        self.exog_columns = None
        self.aic = None
        self.bic = None
        self.metrics = {}
    
    def _check_pmdarima(self):
        """Check if pmdarima is available."""
        try:
            import pmdarima
            return True
        except ImportError:
            logger.error("pmdarima not installed. Run: pip install pmdarima")
            return False
    
    def _prepare_data(self, data: pd.Series) -> np.ndarray:
        """
        Prepare data for SARIMA (handle missing values).
        SARIMA requires complete data without gaps.
        """
        if isinstance(data, pd.Series):
            values = data.values
        else:
            values = data
        
        # Interpolate missing values (SARIMA requires complete data)
        if np.isnan(values).any():
            logger.warning(f"Found {np.isnan(values).sum()} missing values. Interpolating...")
            series = pd.Series(values)
            values = series.interpolate(method='linear').fillna(method='bfill').fillna(method='ffill').values
        
        return values.astype(float)
    
    def check_stationarity(self, data: pd.Series, significance: float = 0.05) -> Dict:
        """
        Check stationarity using Augmented Dickey-Fuller (ADF) test.
        
        The ADF test checks the null hypothesis that a unit root is present
        (i.e., the series is non-stationary). If p-value < significance,
        we reject the null and conclude the series is stationary.
        
        Args:
            data: Time series data
            significance: Significance level for the test (default: 0.05)
            
        Returns:
            Dictionary with test results and interpretation
        """
        try:
            from statsmodels.tsa.stattools import adfuller
            
            values = self._prepare_data(data)
            result = adfuller(values, autolag='AIC')
            
            adf_stat = result[0]
            p_value = result[1]
            critical_values = result[4]
            
            is_stationary = p_value < significance
            
            interpretation = {
                'adf_statistic': round(adf_stat, 4),
                'p_value': round(p_value, 4),
                'critical_values': {k: round(v, 4) for k, v in critical_values.items()},
                'is_stationary': is_stationary,
                'interpretation': (
                    f"Series is {'stationary' if is_stationary else 'non-stationary'} "
                    f"(p-value: {p_value:.4f} {'<' if is_stationary else '>='} {significance})"
                ),
                'recommendation': (
                    "No differencing needed." if is_stationary else
                    "Consider d=1 or log transformation to achieve stationarity."
                )
            }
            
            logger.info(f"ADF Test: {interpretation['interpretation']}")
            return interpretation
            
        except ImportError:
            logger.error("statsmodels not installed for stationarity testing")
            return {'error': 'statsmodels not available'}
    
    def plot_acf_pacf(self, data: pd.Series, lags: int = 48, save_path: Optional[str] = None):
        """
        Plot ACF and PACF for parameter estimation guidance.
        
        ACF (Autocorrelation Function): Shows correlation between observations
        at different lags. Helps identify MA order (q).
        
        PACF (Partial Autocorrelation): Shows direct correlation after removing
        intermediate effects. Helps identify AR order (p).
        
        Args:
            data: Time series data
            lags: Number of lags to plot
            save_path: Optional path to save the plot
        """
        try:
            import matplotlib.pyplot as plt
            from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
            
            values = self._prepare_data(data)
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            
            # ACF Plot
            plot_acf(values, lags=lags, ax=axes[0], alpha=0.05)
            axes[0].set_title('Autocorrelation Function (ACF)', fontweight='bold')
            axes[0].set_xlabel('Lag (hours)')
            axes[0].axvline(x=24, color='red', linestyle='--', alpha=0.5, label='24h (daily)')
            axes[0].legend()
            
            # PACF Plot
            plot_pacf(values, lags=lags, ax=axes[1], alpha=0.05, method='ywm')
            axes[1].set_title('Partial Autocorrelation Function (PACF)', fontweight='bold')
            axes[1].set_xlabel('Lag (hours)')
            axes[1].axvline(x=24, color='red', linestyle='--', alpha=0.5, label='24h (daily)')
            axes[1].legend()
            
            plt.tight_layout()
            
            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                logger.info(f"ACF/PACF plot saved to {save_path}")
            
            plt.close()
            return fig
            
        except ImportError:
            logger.error("statsmodels or matplotlib not available for plotting")
            return None
    
    def auto_fit(self, train_data: pd.Series, seasonal: bool = True, 
                 exog: Optional[pd.DataFrame] = None, 
                 max_p: int = 3, max_q: int = 3,
                 max_P: int = 2, max_Q: int = 2,
                 suppress_warnings: bool = True) -> Dict:
        """
        Automatically find best SARIMA parameters using AIC criterion.
        
        Uses a grid search with stepwise optimization to find optimal
        (p,d,q)(P,D,Q,m) parameters that minimize AIC (Akaike Information Criterion).
        
        Args:
            train_data: Training time series (PM2.5 values)
            seasonal: Whether to fit seasonal component
            exog: Exogenous variables (weather data)
            max_p, max_q: Maximum AR/MA orders to try
            max_P, max_Q: Maximum seasonal AR/MA orders
            suppress_warnings: Suppress convergence warnings
            
        Returns:
            Dictionary with model parameters and information criteria
        """
        if not self._check_pmdarima():
            return {'error': 'pmdarima not available'}
        
        import pmdarima as pm
        
        logger.info("Starting automatic SARIMA parameter selection...")
        logger.info("This may take several minutes for large datasets...")
        
        # Prepare data
        values = self._prepare_data(train_data)
        self.train_data = values
        
        # Prepare exogenous variables
        exog_array = None
        if exog is not None:
            self.exog_columns = exog.columns.tolist()
            exog_array = exog.values[:len(values)]
            # Handle NaN in exog
            if np.isnan(exog_array).any():
                exog_df = pd.DataFrame(exog_array)
                exog_array = exog_df.interpolate().fillna(method='bfill').fillna(0).values
        
        # Auto ARIMA with seasonal component
        self.model = pm.auto_arima(
            values,
            exogenous=exog_array,
            start_p=0, max_p=max_p,
            start_q=0, max_q=max_q,
            d=None,  # Auto-detect
            start_P=0, max_P=max_P,
            start_Q=0, max_Q=max_Q,
            D=None if seasonal else 0,  # Auto-detect seasonal differencing
            m=self.seasonal_period if seasonal else 1,
            seasonal=seasonal,
            stepwise=True,  # Faster than grid search
            trace=True,  # Show progress
            error_action='ignore',
            suppress_warnings=suppress_warnings,
            n_jobs=-1  # Parallel processing
        )
        
        self.is_fitted = True
        self.order = self.model.order
        self.seasonal_order = self.model.seasonal_order
        self.aic = self.model.aic()
        self.bic = self.model.bic()
        
        result = {
            'order': self.order,
            'seasonal_order': self.seasonal_order,
            'aic': round(self.aic, 2),
            'bic': round(self.bic, 2),
            'exog_columns': self.exog_columns,
            'n_observations': len(values)
        }
        
        # Print summary
        print("\n" + "=" * 60)
        print("  SARIMA MODEL - AUTO FIT RESULTS")
        print("=" * 60)
        print(f"  Order (p,d,q): {self.order}")
        print(f"  Seasonal Order (P,D,Q,m): {self.seasonal_order}")
        print(f"  AIC: {self.aic:.2f}")
        print(f"  BIC: {self.bic:.2f}")
        if self.exog_columns:
            print(f"  Exogenous variables: {self.exog_columns}")
        print("=" * 60)
        
        self.model_summary = str(self.model.summary())
        
        return result
    
    def fit_manual(self, train_data: pd.Series, 
                   order: Tuple[int, int, int] = (1, 1, 1),
                   seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 24),
                   exog: Optional[pd.DataFrame] = None) -> Dict:
        """
        Fit SARIMA with manually specified parameters.
        
        Useful for experimentation or when domain knowledge suggests
        specific model structure.
        
        Args:
            train_data: Training time series
            order: ARIMA order (p, d, q)
            seasonal_order: Seasonal order (P, D, Q, m)
            exog: Exogenous variables
            
        Returns:
            Dictionary with model information
        """
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            
            logger.info(f"Fitting SARIMA{order}x{seasonal_order}...")
            
            # Prepare data
            values = self._prepare_data(train_data)
            self.train_data = values
            
            # Prepare exogenous
            exog_array = None
            if exog is not None:
                self.exog_columns = exog.columns.tolist()
                exog_array = exog.values[:len(values)]
                if np.isnan(exog_array).any():
                    exog_df = pd.DataFrame(exog_array)
                    exog_array = exog_df.interpolate().fillna(0).values
            
            # Fit model
            model = SARIMAX(
                values,
                exog=exog_array,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            
            self.model = model.fit(disp=False)
            self.is_fitted = True
            self.order = order
            self.seasonal_order = seasonal_order
            self.aic = self.model.aic
            self.bic = self.model.bic
            
            result = {
                'order': order,
                'seasonal_order': seasonal_order,
                'aic': round(self.aic, 2),
                'bic': round(self.bic, 2),
                'n_observations': len(values)
            }
            
            logger.info(f"Model fitted. AIC: {self.aic:.2f}, BIC: {self.bic:.2f}")
            
            return result
            
        except ImportError:
            logger.error("statsmodels not installed")
            return {'error': 'statsmodels not available'}
    
    def forecast(self, n_hours: int = 6, exog_future: Optional[pd.DataFrame] = None,
                alpha: float = 0.05) -> Dict:
        """
        Generate n-hour ahead forecast with confidence intervals.
        
        Args:
            n_hours: Number of hours to forecast (default: 6)
            exog_future: Future exogenous variables (must match exog columns)
            alpha: Confidence level (default: 0.05 for 95% CI)
            
        Returns:
            Dictionary with predictions and confidence intervals
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call auto_fit() or fit_manual() first.")
        
        # Prepare future exog
        exog_array = None
        if exog_future is not None and self.exog_columns:
            exog_array = exog_future[self.exog_columns].values[:n_hours]
            if np.isnan(exog_array).any():
                exog_array = pd.DataFrame(exog_array).interpolate().fillna(0).values
        
        # Generate forecast based on model type
        try:
            # pmdarima model
            if hasattr(self.model, 'predict'):
                forecast, conf_int = self.model.predict(
                    n_periods=n_hours,
                    exogenous=exog_array,
                    return_conf_int=True,
                    alpha=alpha
                )
                predictions = forecast.tolist()
                conf_lower = conf_int[:, 0].tolist()
                conf_upper = conf_int[:, 1].tolist()
            else:
                # statsmodels SARIMAX model
                forecast = self.model.get_forecast(steps=n_hours, exog=exog_array)
                predictions = forecast.predicted_mean.tolist()
                conf_int = forecast.conf_int(alpha=alpha)
                conf_lower = conf_int.iloc[:, 0].tolist()
                conf_upper = conf_int.iloc[:, 1].tolist()
        except Exception as e:
            logger.error(f"Forecast error: {e}")
            # Fallback to simple prediction
            predictions = [float(self.train_data[-1])] * n_hours
            conf_lower = [p * 0.8 for p in predictions]
            conf_upper = [p * 1.2 for p in predictions]
        
        # Clip to valid PM2.5 range
        predictions = [max(0, min(999, p)) for p in predictions]
        conf_lower = [max(0, p) for p in conf_lower]
        conf_upper = [min(999, p) for p in conf_upper]
        
        # Generate timestamps
        current_time = datetime.now()
        timestamps = [current_time + timedelta(hours=h) for h in range(1, n_hours + 1)]
        
        return {
            'timestamps': timestamps,
            'predictions': predictions,
            'confidence_lower': conf_lower,
            'confidence_upper': conf_upper,
            'model': f'SARIMA{self.order}x{self.seasonal_order}',
            'forecast_generated_at': current_time.isoformat()
        }
    
    def evaluate(self, test_data: pd.Series, exog_test: Optional[pd.DataFrame] = None) -> Dict:
        """
        Evaluate model on test data.
        
        Args:
            test_data: Test time series
            exog_test: Exogenous variables for test period
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        
        y_true = test_data.values if isinstance(test_data, pd.Series) else test_data
        n = len(y_true)
        
        # Generate predictions
        forecast_result = self.forecast(n_hours=n, exog_future=exog_test)
        y_pred = np.array(forecast_result['predictions'])
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        # MAPE
        y_safe = np.where(y_true == 0, 1e-10, y_true)
        mape = np.mean(np.abs((y_true - y_pred) / y_safe)) * 100
        
        self.metrics = {
            'model': f'SARIMA{self.order}x{self.seasonal_order}',
            'rmse': round(float(rmse), 4),
            'mae': round(float(mae), 4),
            'mape': round(float(mape), 2),
            'aic': round(float(self.aic), 2) if self.aic else None,
            'bic': round(float(self.bic), 2) if self.bic else None,
            'samples': n
        }
        
        logger.info(f"Evaluation: RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape:.1f}%")
        
        return self.metrics
    
    def plot_diagnostics(self, save_path: Optional[str] = None):
        """
        Generate diagnostic plots for model validation.
        
        Includes:
        - Residual plot: Should show random scatter around zero
        - QQ plot: Should follow diagonal line for normal residuals
        - ACF of residuals: Should show no significant autocorrelation
        - Histogram: Should approximate normal distribution
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted.")
        
        try:
            import matplotlib.pyplot as plt
            from scipy import stats
            
            # Get residuals
            if hasattr(self.model, 'resid'):
                residuals = self.model.resid()
            else:
                residuals = self.model.resid
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            # 1. Residual plot
            axes[0, 0].plot(residuals, color='#3498db', alpha=0.7)
            axes[0, 0].axhline(y=0, color='red', linestyle='--')
            axes[0, 0].set_title('Residuals Over Time', fontweight='bold')
            axes[0, 0].set_xlabel('Observation')
            axes[0, 0].set_ylabel('Residual')
            axes[0, 0].grid(True, alpha=0.3)
            
            # 2. QQ Plot
            stats.probplot(residuals, dist="norm", plot=axes[0, 1])
            axes[0, 1].set_title('Q-Q Plot (Normality Check)', fontweight='bold')
            axes[0, 1].grid(True, alpha=0.3)
            
            # 3. ACF of residuals
            try:
                from statsmodels.graphics.tsaplots import plot_acf
                plot_acf(residuals, lags=40, ax=axes[1, 0], alpha=0.05)
                axes[1, 0].set_title('ACF of Residuals', fontweight='bold')
            except:
                axes[1, 0].hist(residuals, bins=30, color='#3498db', alpha=0.7)
                axes[1, 0].set_title('Residuals Distribution', fontweight='bold')
            
            # 4. Histogram of residuals
            axes[1, 1].hist(residuals, bins=30, density=True, color='#3498db', alpha=0.7, edgecolor='white')
            x = np.linspace(residuals.min(), residuals.max(), 100)
            axes[1, 1].plot(x, stats.norm.pdf(x, residuals.mean(), residuals.std()), 
                           'r-', linewidth=2, label='Normal')
            axes[1, 1].set_title('Residuals Histogram', fontweight='bold')
            axes[1, 1].set_xlabel('Residual')
            axes[1, 1].set_ylabel('Density')
            axes[1, 1].legend()
            
            # Ljung-Box test
            try:
                from statsmodels.stats.diagnostic import acorr_ljungbox
                lb_result = acorr_ljungbox(residuals, lags=[10, 20], return_df=True)
                lb_pvalue = lb_result['lb_pvalue'].values[-1]
                
                fig.suptitle(
                    f'SARIMA{self.order}x{self.seasonal_order} Diagnostics\n'
                    f'Ljung-Box p-value: {lb_pvalue:.4f} (>0.05 = good)',
                    fontsize=12, fontweight='bold'
                )
            except:
                fig.suptitle(f'SARIMA{self.order}x{self.seasonal_order} Diagnostics',
                            fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            
            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                logger.info(f"Diagnostics saved to {save_path}")
            
            plt.close()
            return fig
            
        except ImportError as e:
            logger.error(f"Plotting dependencies not available: {e}")
            return None
    
    def cross_validate_timeseries(self, data: pd.Series, n_splits: int = 5,
                                   test_size: int = 24) -> Dict:
        """
        Perform walk-forward (expanding window) cross-validation.
        
        This is the correct way to cross-validate time series:
        - Train on all data up to time t
        - Test on next 'test_size' observations
        - Expand training window and repeat
        
        Args:
            data: Complete time series data
            n_splits: Number of CV folds
            test_size: Size of test set in each fold (hours)
            
        Returns:
            Dictionary with average metrics across folds
        """
        if not self._check_pmdarima():
            return {'error': 'pmdarima not available'}
        
        import pmdarima as pm
        
        values = self._prepare_data(data)
        n = len(values)
        
        # Calculate fold sizes
        min_train_size = max(self.seasonal_period * 2, 48)  # At least 2 seasonal cycles
        available = n - min_train_size
        fold_size = available // n_splits
        
        if fold_size < test_size:
            logger.warning(f"Reducing n_splits due to data size")
            n_splits = max(2, available // test_size)
        
        fold_metrics = []
        
        print(f"\nPerforming {n_splits}-fold walk-forward cross-validation...")
        
        for fold in range(n_splits):
            train_end = min_train_size + fold * fold_size + fold_size
            test_end = min(train_end + test_size, n)
            
            train = values[:train_end]
            test = values[train_end:test_end]
            
            if len(test) == 0:
                break
            
            # Fit model on training data
            try:
                model = pm.auto_arima(
                    train,
                    seasonal=True,
                    m=self.seasonal_period,
                    stepwise=True,
                    suppress_warnings=True,
                    error_action='ignore'
                )
                
                # Forecast
                predictions = model.predict(n_periods=len(test))
                
                # Calculate metrics
                rmse = np.sqrt(mean_squared_error(test, predictions))
                mae = mean_absolute_error(test, predictions)
                
                fold_metrics.append({
                    'fold': fold + 1,
                    'train_size': len(train),
                    'test_size': len(test),
                    'rmse': rmse,
                    'mae': mae
                })
                
                print(f"  Fold {fold + 1}: RMSE={rmse:.2f}, MAE={mae:.2f}")
                
            except Exception as e:
                logger.warning(f"Fold {fold + 1} failed: {e}")
        
        if not fold_metrics:
            return {'error': 'Cross-validation failed'}
        
        # Average metrics
        avg_rmse = np.mean([m['rmse'] for m in fold_metrics])
        avg_mae = np.mean([m['mae'] for m in fold_metrics])
        std_rmse = np.std([m['rmse'] for m in fold_metrics])
        
        result = {
            'n_splits': len(fold_metrics),
            'avg_rmse': round(avg_rmse, 4),
            'avg_mae': round(avg_mae, 4),
            'std_rmse': round(std_rmse, 4),
            'fold_results': fold_metrics
        }
        
        print(f"\n  Average RMSE: {avg_rmse:.2f} (±{std_rmse:.2f})")
        print(f"  Average MAE: {avg_mae:.2f}")
        
        return result
    
    def save_model(self, path: str = 'models/sarima_model.pkl'):
        """Save fitted model to file."""
        if not self.is_fitted:
            raise ValueError("No fitted model to save.")
        
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'order': self.order,
            'seasonal_order': self.seasonal_order,
            'aic': self.aic,
            'bic': self.bic,
            'exog_columns': self.exog_columns,
            'metrics': self.metrics,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"SARIMA model saved to {filepath}")
        
        # Also save metrics as JSON
        import json
        metrics_path = filepath.parent / 'sarima_metrics.json'
        with open(metrics_path, 'w') as f:
            json.dump({
                'order': self.order,
                'seasonal_order': self.seasonal_order,
                'aic': self.aic,
                'bic': self.bic,
                'metrics': self.metrics
            }, f, indent=2, default=str)
        
        logger.info(f"Metrics saved to {metrics_path}")
    
    @classmethod
    def load_model(cls, path: str) -> 'SARIMAForecaster':
        """Load saved model from file."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        
        forecaster = cls()
        forecaster.model = model_data['model']
        forecaster.order = model_data['order']
        forecaster.seasonal_order = model_data['seasonal_order']
        forecaster.aic = model_data['aic']
        forecaster.bic = model_data['bic']
        forecaster.exog_columns = model_data.get('exog_columns')
        forecaster.metrics = model_data.get('metrics', {})
        forecaster.is_fitted = True
        
        logger.info(f"SARIMA model loaded from {path}")
        return forecaster


# =============================================================================
# LSTM DEEP LEARNING FORECASTER
# =============================================================================

class LSTMForecaster:
    """
    LSTM (Long Short-Term Memory) neural network forecaster for air quality prediction.
    
    LSTM networks are a type of recurrent neural network (RNN) designed to learn
    long-term dependencies in sequential data. They are particularly effective for
    time series forecasting because they can:
    - Remember patterns over long time periods
    - Handle variable-length input sequences
    - Capture complex non-linear relationships
    
    Architecture Options:
    - Simple LSTM: Single LSTM layer - fast training, good for simple patterns
    - Stacked LSTM: Multiple LSTM layers - captures hierarchical patterns
    - Bidirectional LSTM: Processes sequence forward and backward - best accuracy
    
    Input: 24 hours of historical data
    Output: 6-hour ahead forecast
    """
    
    def __init__(self, sequence_length: int = 24, forecast_horizon: int = 6,
                 architecture: str = 'simple'):
        """
        Initialize LSTM forecaster.
        
        Args:
            sequence_length: Number of historical hours to use (default: 24)
            forecast_horizon: Number of hours to predict (default: 6)
            architecture: Model type - 'simple', 'stacked', or 'bidirectional'
        """
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.architecture = architecture
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.is_trained = False
        self.history = None
        self.metrics = {}
        
    def _check_tensorflow(self):
        """Check if TensorFlow/Keras is available."""
        try:
            import tensorflow as tf
            return True
        except ImportError:
            logger.error("TensorFlow not installed. Run: pip install tensorflow")
            return False
    
    def create_sequences(self, data: np.ndarray, target_idx: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create input sequences and targets for LSTM training.
        
        Transforms time series data into supervised learning format:
        - X: sequences of 'sequence_length' hours
        - y: next 'forecast_horizon' values
        
        Args:
            data: Numpy array of shape (n_samples, n_features)
            target_idx: Index of target column (PM2.5)
            
        Returns:
            Tuple of (X, y) arrays for training
        """
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length - self.forecast_horizon + 1):
            # Input: sequence_length hours of all features
            X.append(data[i:(i + self.sequence_length)])
            # Output: next forecast_horizon values of target only
            y.append(data[(i + self.sequence_length):(i + self.sequence_length + self.forecast_horizon), target_idx])
        
        return np.array(X), np.array(y)
    
    def prepare_data(self, df: pd.DataFrame, target_column: str = 'pm25',
                    feature_columns: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare DataFrame for LSTM training.
        
        Args:
            df: Input DataFrame with time series data
            target_column: Name of target column
            feature_columns: List of feature columns (uses defaults if None)
            
        Returns:
            Tuple of (X, y) arrays
        """
        from sklearn.preprocessing import MinMaxScaler
        
        # Default features
        if feature_columns is None:
            feature_columns = [
                target_column, 'hour', 'day_of_week', 'is_weekend', 'is_rush_hour'
            ]
            # Add weather features if available
            for col in ['temperature', 'humidity', 'wind_speed', 'pressure']:
                if col in df.columns:
                    feature_columns.append(col)
            # Add lag features if available
            for col in ['pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_6h']:
                if col in df.columns:
                    feature_columns.append(col)
        
        # Filter to available columns
        self.feature_columns = [c for c in feature_columns if c in df.columns]
        
        if target_column not in self.feature_columns:
            self.feature_columns.insert(0, target_column)
        
        # Extract and clean data
        data = df[self.feature_columns].values.astype(float)
        
        # Handle NaN
        if np.isnan(data).any():
            data = pd.DataFrame(data).interpolate().fillna(method='bfill').fillna(0).values
        
        # Normalize data (important for LSTM)
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        data_scaled = self.scaler.fit_transform(data)
        
        # Find target index
        target_idx = self.feature_columns.index(target_column)
        
        # Create sequences
        X, y = self.create_sequences(data_scaled, target_idx)
        
        logger.info(f"Prepared {len(X)} sequences with shape X: {X.shape}, y: {y.shape}")
        
        return X, y
    
    def build_model(self, n_features: int, units: int = 64, dropout: float = 0.2):
        """
        Build LSTM model based on selected architecture.
        
        Args:
            n_features: Number of input features
            units: Number of LSTM units per layer
            dropout: Dropout rate for regularization
        """
        if not self._check_tensorflow():
            return None
        
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, Input
        from tensorflow.keras.optimizers import Adam
        
        model = Sequential()
        
        if self.architecture == 'simple':
            # Simple LSTM - single layer
            # Good for: Quick training, simple patterns
            model.add(Input(shape=(self.sequence_length, n_features)))
            model.add(LSTM(units=units, activation='tanh'))
            model.add(Dropout(dropout))
            model.add(Dense(32, activation='relu'))
            model.add(Dense(self.forecast_horizon))
            
        elif self.architecture == 'stacked':
            # Stacked LSTM - multiple layers for hierarchical features
            # Good for: Complex patterns, more training data needed
            model.add(Input(shape=(self.sequence_length, n_features)))
            model.add(LSTM(units=units, return_sequences=True, activation='tanh'))
            model.add(Dropout(dropout))
            model.add(LSTM(units=units // 2, return_sequences=True, activation='tanh'))
            model.add(Dropout(dropout))
            model.add(LSTM(units=units // 4, activation='tanh'))
            model.add(Dropout(dropout))
            model.add(Dense(32, activation='relu'))
            model.add(Dense(self.forecast_horizon))
            
        elif self.architecture == 'bidirectional':
            # Bidirectional LSTM - processes forward and backward
            # Good for: Best accuracy, captures future context
            model.add(Input(shape=(self.sequence_length, n_features)))
            model.add(Bidirectional(LSTM(units=units, return_sequences=True, activation='tanh')))
            model.add(Dropout(dropout))
            model.add(Bidirectional(LSTM(units=units // 2, activation='tanh')))
            model.add(Dropout(dropout))
            model.add(Dense(32, activation='relu'))
            model.add(Dense(self.forecast_horizon))
        
        else:
            raise ValueError(f"Unknown architecture: {self.architecture}")
        
        # Compile with Adam optimizer and MSE loss
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        self.model = model
        logger.info(f"Built {self.architecture} LSTM model with {model.count_params()} parameters")
        
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
             X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
             epochs: int = 50, batch_size: int = 32, 
             early_stopping: bool = True, verbose: int = 1) -> Dict:
        """
        Train the LSTM model.
        
        Args:
            X_train: Training sequences
            y_train: Training targets
            X_val: Validation sequences (optional)
            y_val: Validation targets (optional)
            epochs: Number of training epochs
            batch_size: Training batch size
            early_stopping: Use early stopping to prevent overfitting
            verbose: Verbosity level (0=silent, 1=progress, 2=one line per epoch)
            
        Returns:
            Dictionary with training history
        """
        if not self._check_tensorflow():
            return {'error': 'TensorFlow not available'}
        
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        
        # Build model if not already built
        if self.model is None:
            n_features = X_train.shape[2]
            self.build_model(n_features)
        
        callbacks = []
        
        if early_stopping:
            # Stop training when validation loss stops improving
            callbacks.append(EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ))
            
            # Reduce learning rate when loss plateaus
            callbacks.append(ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            ))
        
        # Prepare validation data
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        elif X_val is None:
            # Use 20% of training data for validation
            split_idx = int(len(X_train) * 0.8)
            X_val, y_val = X_train[split_idx:], y_train[split_idx:]
            X_train, y_train = X_train[:split_idx], y_train[:split_idx]
            validation_data = (X_val, y_val)
        
        logger.info(f"Training LSTM on {len(X_train)} samples, validating on {len(X_val)} samples")
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        self.is_trained = True
        
        # Get final metrics
        final_loss = self.history.history['loss'][-1]
        final_val_loss = self.history.history.get('val_loss', [None])[-1]
        
        result = {
            'architecture': self.architecture,
            'epochs_trained': len(self.history.history['loss']),
            'final_loss': round(float(final_loss), 6),
            'final_val_loss': round(float(final_val_loss), 6) if final_val_loss else None,
            'parameters': self.model.count_params()
        }
        
        logger.info(f"Training complete. Final loss: {final_loss:.6f}")
        
        return result
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on input sequences.
        
        Args:
            X: Input sequences of shape (n_samples, sequence_length, n_features)
            
        Returns:
            Predictions of shape (n_samples, forecast_horizon)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        predictions_scaled = self.model.predict(X, verbose=0)
        
        # Inverse transform predictions (only for target column)
        if self.scaler is not None:
            # Create a dummy array to inverse transform
            n_features = self.scaler.n_features_in_
            dummy = np.zeros((predictions_scaled.shape[0] * predictions_scaled.shape[1], n_features))
            dummy[:, 0] = predictions_scaled.flatten()  # Target is first column
            
            predictions_unscaled = self.scaler.inverse_transform(dummy)[:, 0]
            predictions = predictions_unscaled.reshape(predictions_scaled.shape)
        else:
            predictions = predictions_scaled
        
        # Clip to valid PM2.5 range
        return np.clip(predictions, 0, 999)
    
    def predict_next_6_hours(self, recent_data: pd.DataFrame,
                            current_timestamp: Optional[datetime] = None) -> Dict:
        """
        Generate 6-hour forecast from recent data.
        
        Args:
            recent_data: DataFrame with at least 'sequence_length' rows
            current_timestamp: Current time for timestamp generation
            
        Returns:
            Forecast dictionary with predictions and confidence
        """
        if not self.is_trained:
            raise ValueError("Model not trained.")
        
        current_timestamp = current_timestamp or datetime.now()
        
        # Prepare input sequence
        if len(recent_data) < self.sequence_length:
            logger.warning(f"Need {self.sequence_length} rows, got {len(recent_data)}. Padding...")
            recent_data = pd.concat([recent_data] * (self.sequence_length // len(recent_data) + 1))
        
        # Extract features and scale
        data = recent_data[self.feature_columns].tail(self.sequence_length).values.astype(float)
        
        if np.isnan(data).any():
            data = pd.DataFrame(data).interpolate().fillna(0).values
        
        data_scaled = self.scaler.transform(data)
        X = data_scaled.reshape(1, self.sequence_length, -1)
        
        # Predict
        predictions = self.predict(X)[0].tolist()
        
        # Generate timestamps
        timestamps = [current_timestamp + timedelta(hours=h) for h in range(1, self.forecast_horizon + 1)]
        
        # Estimate confidence intervals (using prediction variance heuristic)
        std_estimate = np.std(predictions) * 0.15
        confidence_lower = [max(0, p - 1.96 * std_estimate) for p in predictions]
        confidence_upper = [min(999, p + 1.96 * std_estimate) for p in predictions]
        
        return {
            'timestamps': timestamps,
            'predictions': predictions,
            'confidence_lower': confidence_lower,
            'confidence_upper': confidence_upper,
            'model': f'LSTM-{self.architecture}',
            'forecast_generated_at': current_timestamp.isoformat()
        }
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test sequences
            y_test: Test targets (scaled)
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model not trained.")
        
        # Get predictions
        y_pred_scaled = self.model.predict(X_test, verbose=0)
        
        # Inverse transform
        if self.scaler is not None:
            n_features = self.scaler.n_features_in_
            
            # Inverse transform y_test
            dummy_true = np.zeros((y_test.shape[0] * y_test.shape[1], n_features))
            dummy_true[:, 0] = y_test.flatten()
            y_true = self.scaler.inverse_transform(dummy_true)[:, 0]
            
            # Inverse transform y_pred
            dummy_pred = np.zeros((y_pred_scaled.shape[0] * y_pred_scaled.shape[1], n_features))
            dummy_pred[:, 0] = y_pred_scaled.flatten()
            y_pred = self.scaler.inverse_transform(dummy_pred)[:, 0]
        else:
            y_true = y_test.flatten()
            y_pred = y_pred_scaled.flatten()
        
        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        y_safe = np.where(y_true == 0, 1e-10, y_true)
        mape = np.mean(np.abs((y_true - y_pred) / y_safe)) * 100
        
        self.metrics = {
            'model': f'LSTM-{self.architecture}',
            'rmse': round(float(rmse), 4),
            'mae': round(float(mae), 4),
            'mape': round(float(mape), 2),
            'samples': len(y_true)
        }
        
        logger.info(f"Evaluation: RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape:.1f}%")
        
        return self.metrics
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """Plot training and validation loss curves."""
        if self.history is None:
            raise ValueError("No training history. Train the model first.")
        
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Loss
            axes[0].plot(self.history.history['loss'], label='Training Loss')
            if 'val_loss' in self.history.history:
                axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
            axes[0].set_title('Model Loss (MSE)', fontweight='bold')
            axes[0].set_xlabel('Epoch')
            axes[0].set_ylabel('Loss')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # MAE
            axes[1].plot(self.history.history['mae'], label='Training MAE')
            if 'val_mae' in self.history.history:
                axes[1].plot(self.history.history['val_mae'], label='Validation MAE')
            axes[1].set_title('Model MAE', fontweight='bold')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('MAE')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                logger.info(f"Training history saved to {save_path}")
            
            plt.close()
            return fig
            
        except ImportError:
            logger.error("matplotlib not available")
            return None
    
    def save_model(self, path: str = 'models/lstm_model'):
        """Save model and scaler to files."""
        if not self.is_trained:
            raise ValueError("No trained model to save.")
        
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save Keras model
        self.model.save(f"{path}.keras")
        logger.info(f"LSTM model saved to {path}.keras")
        
        # Save metadata and scaler
        metadata = {
            'architecture': self.architecture,
            'sequence_length': self.sequence_length,
            'forecast_horizon': self.forecast_horizon,
            'feature_columns': self.feature_columns,
            'scaler': self.scaler,
            'metrics': self.metrics,
            'saved_at': datetime.now().isoformat()
        }
        
        with open(f"{path}_metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Metadata saved to {path}_metadata.pkl")
        
        # Save metrics as JSON
        import json
        with open(f"{path}_metrics.json", 'w') as f:
            json.dump({k: v for k, v in self.metrics.items()}, f, indent=2, default=str)
    
    @classmethod
    def load_model(cls, path: str) -> 'LSTMForecaster':
        """Load saved model from files."""
        try:
            from tensorflow.keras.models import load_model as keras_load
        except ImportError:
            raise ImportError("TensorFlow required to load LSTM model")
        
        # Load Keras model
        model = keras_load(f"{path}.keras")
        
        # Load metadata
        with open(f"{path}_metadata.pkl", 'rb') as f:
            metadata = pickle.load(f)
        
        # Reconstruct forecaster
        forecaster = cls(
            sequence_length=metadata['sequence_length'],
            forecast_horizon=metadata['forecast_horizon'],
            architecture=metadata['architecture']
        )
        forecaster.model = model
        forecaster.scaler = metadata['scaler']
        forecaster.feature_columns = metadata['feature_columns']
        forecaster.metrics = metadata.get('metrics', {})
        forecaster.is_trained = True
        
        logger.info(f"LSTM model loaded from {path}")
        return forecaster
    
    def summary(self):
        """Print model summary."""
        if self.model is not None:
            print(f"\n{'='*50}")
            print(f"LSTM Forecaster - {self.architecture.upper()}")
            print(f"{'='*50}")
            print(f"Sequence length: {self.sequence_length} hours")
            print(f"Forecast horizon: {self.forecast_horizon} hours")
            print(f"Features: {len(self.feature_columns) if self.feature_columns else 'Not set'}")
            print(f"Trained: {self.is_trained}")
            print(f"{'='*50}")
            self.model.summary()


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


# =============================================================================
# HYBRID ENSEMBLE FORECASTER (LSTM + XGBoost)
# =============================================================================

class HybridEnsembleForecaster:
    """
    Hybrid ensemble combining LSTM and XGBoost predictions.
    - LSTM: Captures temporal dependencies and sequential patterns
    - XGBoost: Handles feature interactions and non-linear relationships
    - Ensemble: Weighted average for robust predictions
    """
    
    def __init__(self, lstm_weight: float = 0.6, lstm_architecture: str = 'bidirectional'):
        self.lstm = LSTMForecaster(architecture=lstm_architecture)
        self.xgboost = XGBoostForecaster()
        self.lstm_weight = lstm_weight
        self.xgb_weight = 1 - lstm_weight
        self.is_trained = False
        self.metrics = {}
    
    def train(self, df: pd.DataFrame, target_col: str = 'pm25', 
             epochs: int = 30, verbose: int = 0) -> Dict:
        """Train both LSTM and XGBoost models."""
        logger.info("Training Hybrid Ensemble (LSTM + XGBoost)...")
        
        # Train LSTM
        X_lstm, y_lstm = self.lstm.prepare_data(df, target_col)
        split = int(len(X_lstm) * 0.8)
        lstm_result = self.lstm.train(
            X_lstm[:split], y_lstm[:split], 
            X_lstm[split:], y_lstm[split:],
            epochs=epochs, verbose=verbose
        )
        
        # Train XGBoost
        X_xgb = df.drop(columns=[target_col, 'timestamp'], errors='ignore')
        y_xgb = df[target_col]
        xgb_result = self.xgboost.train(X_xgb, y_xgb)
        
        self.is_trained = True
        
        return {
            'lstm': lstm_result,
            'xgboost': xgb_result,
            'ensemble_weights': {'lstm': self.lstm_weight, 'xgboost': self.xgb_weight}
        }
    
    def predict_next_6_hours(self, recent_data: pd.DataFrame,
                            current_timestamp: Optional[datetime] = None) -> Dict:
        """Generate 6-hour forecast using ensemble."""
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")
        
        # Get predictions from both models
        lstm_pred = self.lstm.predict_next_6_hours(recent_data, current_timestamp)
        xgb_pred = self.xgboost.predict_next_6_hours(recent_data.tail(1), current_timestamp)
        
        # Weighted ensemble
        predictions = [
            self.lstm_weight * l + self.xgb_weight * x
            for l, x in zip(lstm_pred['predictions'], xgb_pred['predictions'])
        ]
        
        # Ensemble confidence intervals
        confidence_lower = [
            self.lstm_weight * l + self.xgb_weight * x
            for l, x in zip(lstm_pred['confidence_lower'], xgb_pred['confidence_lower'])
        ]
        confidence_upper = [
            self.lstm_weight * l + self.xgb_weight * x
            for l, x in zip(lstm_pred['confidence_upper'], xgb_pred['confidence_upper'])
        ]
        
        return {
            'timestamps': lstm_pred['timestamps'],
            'predictions': predictions,
            'confidence_lower': confidence_lower,
            'confidence_upper': confidence_upper,
            'model': f'Hybrid-Ensemble (LSTM:{self.lstm_weight:.0%}, XGB:{self.xgb_weight:.0%})',
            'forecast_generated_at': lstm_pred['forecast_generated_at']
        }
    
    def evaluate(self, test_data: pd.DataFrame, target_col: str = 'pm25') -> Dict:
        """Evaluate ensemble on test data."""
        # Prepare LSTM test data
        X_lstm, y_lstm = self.lstm.prepare_data(test_data, target_col)
        lstm_metrics = self.lstm.evaluate(X_lstm, y_lstm)
        
        # Prepare XGBoost test data
        X_xgb = test_data.drop(columns=[target_col, 'timestamp'], errors='ignore')
        y_xgb = test_data[target_col]
        xgb_metrics = self.xgboost.evaluate(X_xgb, y_xgb)
        
        self.metrics = {
            'lstm': lstm_metrics,
            'xgboost': xgb_metrics,
            'ensemble_weights': {'lstm': self.lstm_weight, 'xgboost': self.xgb_weight}
        }
        
        return self.metrics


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
