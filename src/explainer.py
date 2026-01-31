"""
Explainer Module for AeroGuard
Provides model interpretability using SHAP and feature importance analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
import shap
import matplotlib.pyplot as plt
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PollutionExplainer:
    """
    Simple SHAP-based explainer for air quality models.
    Identifies top contributing factors to prediction.
    """
    
    def __init__(self, model, X_background: Optional[pd.DataFrame] = None):
        """
        Initialize explainer.
        
        Args:
            model: Trained XGBoost model
            X_background: Background data for SHAP (optional for TreeExplainer)
        """
        self.model = model
        try:
            # TreeExplainer is best for XGBoost/RandomForest
            self.explainer = shap.TreeExplainer(model)
            logger.info("Initialized SHAP TreeExplainer")
        except Exception as e:
            logger.warning(f"TreeExplainer failed, falling back to default: {e}")
            self.explainer = shap.Explainer(model)
            
    def get_top_factors(self, X_current: pd.DataFrame, n: int = 3) -> Dict:
        """
        Get top contributing features for a single valid observation.
        
        Args:
            X_current: DataFrame with current conditions (single row)
            n: Number of top factors to return
            
        Returns:
            Dictionary with top factors and metadata
        """
        try:
            # Ensure X_current is a DataFrame
            if isinstance(X_current, pd.Series):
                X_current = X_current.to_frame().T
            
            # Calculate SHAP values
            shap_values = self.explainer.shap_values(X_current)
            
            # Handle different SHAP output formats (array vs explanations object)
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            # For a single prediction, shap_values is typically (1, n_features)
            # Flatten if necessary
            if len(shap_values.shape) > 1:
                sv = shap_values[0]
            else:
                sv = shap_values
                
            # Get feature names
            feature_names = X_current.columns.tolist()
            
            # Create list of (feature, contribution)
            contributions = []
            for feat, val in zip(feature_names, sv):
                contributions.append({
                    'feature': feat,
                    'contribution': float(val),
                    'direction': 'increases' if val > 0 else 'decreases'
                })
            
            # Sort by absolute contribution magnitude
            contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)
            
            return {
                'top_factors': contributions[:n]
            }
            
        except Exception as e:
            logger.error(f"Error calculating top factors: {e}")
            return {'top_factors': []}

    def plot_feature_importance(self, save_path: Optional[str] = None):
        """
        Generate simple feature importance plot.
        
        Args:
            save_path: Optional path to save the plot
        """
        try:
            # We can't easily plot global importance without stored shap_values from a large dataset.
            # So we'll use the model's native feature importance if available, 
            # or skip global summary if we only have the explainer.
            
            if hasattr(self.model, 'feature_importances_') and hasattr(self.model, 'feature_names_in_'):
                # Use XGBoost/Sklearn built-in importance
                importances = self.model.feature_importances_
                features = self.model.feature_names_in_
                
                indices = np.argsort(importances)[::-1][:10] # Top 10
                
                plt.figure(figsize=(10, 6))
                plt.title("Feature Importance (Top 10)")
                plt.bar(range(len(indices)), importances[indices], align='center')
                plt.xticks(range(len(indices)), [features[i] for i in indices], rotation=45, ha='right')
                plt.tight_layout()
                
                if save_path:
                    plt.savefig(save_path)
                    logger.info(f"Saved feature importance plot to {save_path}")
                else:
                    plt.show()
                plt.close()
            else:
                logger.warning("Model does not support native feature importance plotting")
                
        except Exception as e:
            logger.error(f"Error plotting feature importance: {e}")


def explain_forecast(model, X: np.ndarray, feature_names: List[str], prediction: float) -> Dict:
    """Quick wrapper for backward compatibility."""
    try:
        if isinstance(X, np.ndarray):
            X_df = pd.DataFrame(X.reshape(1, -1), columns=feature_names)
        else:
            X_df = X
            
        explainer = PollutionExplainer(model)
        return explainer.get_top_factors(X_df)
    except Exception as e:
        logger.error(f"explain_forecast failed: {e}")
        return {}


def generate_explanation(
    current_conditions: Dict,
    forecast: List[float],
    shap_top_factors: List[Dict]
) -> str:
    """
    Generate natural language explanations for AQI predictions.
    
    Args:
        current_conditions: Dict with keys like 'wind_speed', 'humidity', 
                           'is_rush_hour', 'pm25_lag_6h', etc.
        forecast: List of forecasted AQI values for next hours
        shap_top_factors: List of dicts with 'feature' and 'contribution' keys
        
    Returns:
        Human-readable explanation string combining top factors
    """
    explanations = []
    
    # Wind speed check
    wind_speed = current_conditions.get('wind_speed', None)
    if wind_speed is not None and wind_speed < 2:
        explanations.append(f"🌫️ Low wind speed ({wind_speed:.1f} m/s) is preventing pollutant dispersion")
    
    # Rush hour check
    is_rush_hour = current_conditions.get('is_rush_hour', False)
    if is_rush_hour:
        explanations.append("🚗 Rush hour traffic is contributing to elevated emissions")
    
    # Humidity check
    humidity = current_conditions.get('humidity', None)
    if humidity is not None and humidity > 75:
        explanations.append(f"💧 High humidity ({humidity:.0f}%) is trapping pollutants near ground level")
    
    # PM2.5 lag check
    pm25_lag_6h = current_conditions.get('pm25_lag_6h', None)
    pm25_threshold = current_conditions.get('pm25_lag_threshold', 35)  # Default WHO guideline
    if pm25_lag_6h is not None and pm25_lag_6h > pm25_threshold:
        explanations.append("⏰ Pollution has persisted for past 6+ hours")
    
    # Forecast trend analysis
    if len(forecast) >= 2:
        trend = forecast[-1] - forecast[0]
        if trend > 5:  # Significant increase threshold
            explanations.append("📈 AQI expected to rise over next 3 hours")
        elif trend < -5:  # Significant decrease threshold
            explanations.append("📉 Conditions expected to improve soon")
    
    # Add SHAP-based explanations for top factors not already covered
    covered_features = {'wind_speed', 'is_rush_hour', 'humidity', 'pm25_lag_6h'}
    shap_explanations = []
    
    for factor in shap_top_factors[:3]:
        feature = factor.get('feature', '')
        contribution = factor.get('contribution', 0)
        
        # Skip if already explained by template
        if any(covered in feature.lower() for covered in covered_features):
            continue
            
        direction = "increasing" if contribution > 0 else "decreasing"
        feature_display = feature.replace('_', ' ').title()
        shap_explanations.append(f"📊 {feature_display} is {direction} the AQI prediction")
    
    # Combine explanations (prioritize template-based, then add SHAP)
    all_explanations = explanations + shap_explanations
    
    # Return top 2-3 most relevant factors
    if not all_explanations:
        return "✅ Current conditions are within normal parameters."
    
    # Limit to top 3 explanations
    selected = all_explanations[:3]
    
    return "\n".join(selected)


if __name__ == "__main__":
    from sklearn.ensemble import RandomForestRegressor
    
    # Simple test
    np.random.seed(42)
    X = pd.DataFrame(np.random.randn(10, 5), columns=['f1', 'f2', 'f3', 'f4', 'f5'])
    y = X['f1'] * 2 + X['f2'] * -1.5 + np.random.randn(10) * 0.1
    
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X, y)
    
    explainer = PollutionExplainer(model)
    
    print("Top factors for first sample:")
    result = explainer.get_top_factors(X.iloc[0:1])
    print(result)

