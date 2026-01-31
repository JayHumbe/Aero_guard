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
