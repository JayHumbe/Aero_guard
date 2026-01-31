"""
Forecasting Module for AeroGuard
Implements multiple forecasting models for air quality prediction.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
from typing import Dict, List, Optional, Tuple, Union
import logging
import pickle
from pathlib import Path
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AirQualityForecaster:
    """
    Multi-model forecasting system for air quality prediction.
    Supports various ML models and ensemble methods.
    """
    
    AVAILABLE_MODELS = {
        'xgboost': xgb.XGBRegressor,
        'random_forest': RandomForestRegressor,
        'gradient_boosting': GradientBoostingRegressor,
        'linear': LinearRegression,
        'ridge': Ridge
    }
    
    def __init__(self, model_type: str = 'xgboost', **model_params):
        """
        Initialize the forecaster.
        
        Args:
            model_type: Type of model to use
            **model_params: Additional parameters for the model
        """
        self.model_type = model_type
        self.model_params = model_params
        self.model = self._create_model(model_type, model_params)
        self.feature_names = None
        self.metrics = {}
        self.fitted = False
        
    def _create_model(self, model_type: str, params: Dict):
        """Create a model instance."""
        if model_type not in self.AVAILABLE_MODELS:
            raise ValueError(f"Unknown model type: {model_type}")
        
        default_params = self._get_default_params(model_type)
        default_params.update(params)
        
        return self.AVAILABLE_MODELS[model_type](**default_params)
    
    def _get_default_params(self, model_type: str) -> Dict:
        """Get default parameters for each model type."""
        defaults = {
            'xgboost': {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'n_jobs': -1
            },
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 10,
                'random_state': 42,
                'n_jobs': -1
            },
            'gradient_boosting': {
                'n_estimators': 100,
                'max_depth': 5,
                'learning_rate': 0.1,
                'random_state': 42
            },
            'linear': {},
            'ridge': {'alpha': 1.0}
        }
        return defaults.get(model_type, {})
    
    def fit(
        self, 
        X: Union[pd.DataFrame, np.ndarray], 
        y: Union[pd.Series, np.ndarray],
        validation_split: float = 0.2
    ) -> Dict:
        """
        Train the forecasting model.
        
        Args:
            X: Feature matrix
            y: Target values
            validation_split: Fraction of data for validation
            
        Returns:
            Dictionary of training metrics
        """
        # Store feature names if DataFrame
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        
        if isinstance(y, pd.Series):
            y = y.values
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, shuffle=False
        )
        
        # Train model
        logger.info(f"Training {self.model_type} model...")
        self.model.fit(X_train, y_train)
        
        # Calculate metrics
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)
        
        self.metrics = {
            'train_mae': mean_absolute_error(y_train, train_pred),
            'train_rmse': np.sqrt(mean_squared_error(y_train, train_pred)),
            'train_r2': r2_score(y_train, train_pred),
            'val_mae': mean_absolute_error(y_val, val_pred),
            'val_rmse': np.sqrt(mean_squared_error(y_val, val_pred)),
            'val_r2': r2_score(y_val, val_pred)
        }
        
        self.fitted = True
        logger.info(f"Training complete. Val MAE: {self.metrics['val_mae']:.2f}")
        
        return self.metrics
    
    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of predictions
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        predictions = self.model.predict(X)
        return np.clip(predictions, 0, 500)  # AQI range
    
    def forecast_horizon(
        self, 
        last_known_data: pd.DataFrame,
        horizon: int = 24,
        feature_generator = None
    ) -> pd.DataFrame:
        """
        Forecast for multiple time steps ahead.
        
        Args:
            last_known_data: Last known data points
            horizon: Number of time steps to forecast
            feature_generator: Function to generate features for future timestamps
            
        Returns:
            DataFrame with forecasted values
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before forecasting")
        
        forecasts = []
        current_data = last_known_data.copy()
        
        for i in range(horizon):
            # This is a simplified version - in production, you'd need
            # to properly generate features for each future timestamp
            if len(current_data) > 0:
                X = current_data.iloc[-1:][self.feature_names].values
                pred = self.predict(X)[0]
            else:
                pred = 50  # Default prediction
            
            forecast_time = datetime.now() + timedelta(hours=i + 1)
            forecasts.append({
                'timestamp': forecast_time,
                'predicted_aqi': pred,
                'confidence_lower': max(0, pred - 15),
                'confidence_upper': min(500, pred + 15)
            })
        
        return pd.DataFrame(forecasts)
    
    def cross_validate(
        self, 
        X: Union[pd.DataFrame, np.ndarray], 
        y: Union[pd.Series, np.ndarray],
        n_splits: int = 5
    ) -> Dict:
        """
        Perform time series cross-validation.
        
        Args:
            X: Feature matrix
            y: Target values
            n_splits: Number of CV splits
            
        Returns:
            Dictionary of CV metrics
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        mae_scores = []
        rmse_scores = []
        r2_scores = []
        
        for train_idx, val_idx in tscv.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Create fresh model for each fold
            model = self._create_model(self.model_type, self.model_params)
            model.fit(X_train, y_train)
            
            predictions = model.predict(X_val)
            
            mae_scores.append(mean_absolute_error(y_val, predictions))
            rmse_scores.append(np.sqrt(mean_squared_error(y_val, predictions)))
            r2_scores.append(r2_score(y_val, predictions))
        
        return {
            'mae_mean': np.mean(mae_scores),
            'mae_std': np.std(mae_scores),
            'rmse_mean': np.mean(rmse_scores),
            'rmse_std': np.std(rmse_scores),
            'r2_mean': np.mean(r2_scores),
            'r2_std': np.std(r2_scores)
        }
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the model.
        
        Returns:
            DataFrame with feature importances
        """
        if not self.fitted:
            raise ValueError("Model must be fitted first")
        
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importances = np.abs(self.model.coef_)
        else:
            return pd.DataFrame()
        
        if self.feature_names:
            df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importances
            })
        else:
            df = pd.DataFrame({
                'feature': [f'feature_{i}' for i in range(len(importances))],
                'importance': importances
            })
        
        return df.sort_values('importance', ascending=False).reset_index(drop=True)
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model to disk."""
        if not self.fitted:
            raise ValueError("Cannot save unfitted model")
        
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'model_params': self.model_params,
            'feature_names': self.feature_names,
            'metrics': self.metrics
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'AirQualityForecaster':
        """Load a trained model from disk."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        forecaster = cls(
            model_type=model_data['model_type'],
            **model_data['model_params']
        )
        forecaster.model = model_data['model']
        forecaster.feature_names = model_data['feature_names']
        forecaster.metrics = model_data['metrics']
        forecaster.fitted = True
        
        return forecaster


class EnsembleForecaster:
    """
    Ensemble forecaster combining multiple models.
    """
    
    def __init__(self, models: List[str] = None, weights: List[float] = None):
        """
        Initialize ensemble forecaster.
        
        Args:
            models: List of model types to use
            weights: Weights for each model (if None, use equal weights)
        """
        self.model_types = models or ['xgboost', 'random_forest', 'gradient_boosting']
        self.weights = weights or [1.0 / len(self.model_types)] * len(self.model_types)
        self.models = []
        self.fitted = False
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Train all models in the ensemble."""
        all_metrics = {}
        self.models = []
        
        for model_type in self.model_types:
            logger.info(f"Training {model_type}...")
            forecaster = AirQualityForecaster(model_type=model_type)
            metrics = forecaster.fit(X, y)
            self.models.append(forecaster)
            all_metrics[model_type] = metrics
        
        self.fitted = True
        return all_metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make weighted ensemble predictions."""
        if not self.fitted:
            raise ValueError("Ensemble must be fitted first")
        
        predictions = np.zeros(len(X))
        
        for model, weight in zip(self.models, self.weights):
            predictions += weight * model.predict(X)
        
        return np.clip(predictions, 0, 500)


def train_and_evaluate(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = 'aqi',
    model_type: str = 'xgboost'
) -> Tuple[AirQualityForecaster, Dict]:
    """
    Complete training and evaluation pipeline.
    
    Args:
        df: Input DataFrame
        feature_cols: List of feature column names
        target_col: Target column name
        model_type: Type of model to use
        
    Returns:
        Tuple of (trained forecaster, metrics)
    """
    X = df[feature_cols]
    y = df[target_col]
    
    forecaster = AirQualityForecaster(model_type=model_type)
    metrics = forecaster.fit(X, y)
    
    # Also do cross-validation
    cv_metrics = forecaster.cross_validate(X, y)
    metrics.update({f'cv_{k}': v for k, v in cv_metrics.items()})
    
    return forecaster, metrics


if __name__ == "__main__":
    # Example usage
    from data_loader import get_data_loader
    from preprocessing import preprocess_pipeline
    
    loader = get_data_loader(use_mock=True)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    df = loader.fetch_historical_data("Delhi", start_date, end_date)
    processed_df, preprocessor = preprocess_pipeline(df)
    
    # Get feature columns
    exclude_cols = ['aqi', 'timestamp', 'city', 'date']
    feature_cols = [c for c in processed_df.select_dtypes(include=[np.number]).columns 
                   if c not in exclude_cols]
    
    # Remove rows with NaN (from lag features)
    processed_df = processed_df.dropna()
    
    # Train model
    forecaster, metrics = train_and_evaluate(
        processed_df,
        feature_cols,
        target_col='aqi',
        model_type='xgboost'
    )
    
    print("\nTraining Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    print("\nFeature Importance (Top 10):")
    print(forecaster.get_feature_importance().head(10))
