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


class ModelExplainer:
    """Provides interpretability for forecasting models using SHAP."""
    
    def __init__(self, model, feature_names: Optional[List[str]] = None):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
        
    def initialize_explainer(self, X_background: np.ndarray, explainer_type: str = 'tree'):
        """Initialize the SHAP explainer with background data."""
        try:
            if explainer_type == 'tree':
                self.explainer = shap.TreeExplainer(self.model)
            elif explainer_type == 'kernel':
                self.explainer = shap.KernelExplainer(self.model.predict, X_background[:100])
            else:
                self.explainer = shap.Explainer(self.model, X_background[:100])
            logger.info(f"Initialized {explainer_type} explainer")
        except Exception as e:
            logger.warning(f"TreeExplainer failed, using KernelExplainer: {e}")
            self.explainer = shap.KernelExplainer(self.model.predict, X_background[:50])
    
    def compute_shap_values(self, X: np.ndarray) -> np.ndarray:
        """Compute SHAP values for given input data."""
        if self.explainer is None:
            raise ValueError("Explainer not initialized. Call initialize_explainer first.")
        self.shap_values = self.explainer.shap_values(X)
        return self.shap_values
    
    def get_feature_importance(self, X: np.ndarray) -> pd.DataFrame:
        """Get global feature importance from SHAP values."""
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        importance = np.abs(self.shap_values).mean(axis=0)
        names = self.feature_names or [f'feature_{i}' for i in range(len(importance))]
        
        return pd.DataFrame({
            'feature': names,
            'importance': importance,
            'importance_pct': importance / importance.sum() * 100
        }).sort_values('importance', ascending=False).reset_index(drop=True)
    
    def explain_prediction(self, X_single: np.ndarray, prediction: float) -> Dict:
        """Explain a single prediction."""
        if self.explainer is None:
            raise ValueError("Explainer not initialized")
        
        shap_vals = self.explainer.shap_values(X_single.reshape(1, -1))[0]
        names = self.feature_names or [f'feature_{i}' for i in range(len(shap_vals))]
        
        contributions = sorted(zip(names, shap_vals, X_single), key=lambda x: abs(x[1]), reverse=True)
        
        return {
            'prediction': prediction,
            'base_value': float(self.explainer.expected_value) if hasattr(self.explainer, 'expected_value') else 0,
            'top_contributors': [{'feature': f, 'contribution': round(c, 4), 'value': round(v, 4)} 
                                for f, c, v in contributions[:5]],
            'all_contributions': {f: round(c, 4) for f, c, _ in contributions}
        }
    
    def plot_summary(self, X: np.ndarray, save_path: Optional[str] = None):
        """Generate SHAP summary plot."""
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(self.shap_values, X, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Summary plot saved to {save_path}")
        plt.close()
    
    def plot_waterfall(self, X_single: np.ndarray, save_path: Optional[str] = None):
        """Generate waterfall plot for single prediction."""
        if self.explainer is None:
            raise ValueError("Explainer not initialized")
        
        shap_vals = self.explainer(X_single.reshape(1, -1))
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(shap_vals[0], show=False)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def generate_explanation_text(self, explanation: Dict) -> str:
        """Generate human-readable explanation text."""
        lines = [f"Predicted AQI: {explanation['prediction']:.1f}", "", "Key factors:"]
        
        for item in explanation['top_contributors'][:3]:
            direction = "increased" if item['contribution'] > 0 else "decreased"
            lines.append(f"  • {item['feature']}: {direction} prediction by {abs(item['contribution']):.2f}")
        
        return "\n".join(lines)


def explain_forecast(model, X: np.ndarray, feature_names: List[str], prediction: float) -> Dict:
    """Quick function to explain a single forecast."""
    explainer = ModelExplainer(model, feature_names)
    explainer.initialize_explainer(X)
    return explainer.explain_prediction(X[-1], prediction)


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
    
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X[:, 0] * 2 + X[:, 1] * 1.5 + np.random.randn(100) * 0.1
    
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)
    
    feature_names = ['pm25_lag', 'temperature', 'humidity', 'wind_speed', 'hour']
    explainer = ModelExplainer(model, feature_names)
    explainer.initialize_explainer(X)
    
    importance = explainer.get_feature_importance(X)
    print("Feature Importance:")
    print(importance)
    
    explanation = explainer.explain_prediction(X[0], model.predict(X[:1])[0])
    print("\n" + explainer.generate_explanation_text(explanation))
