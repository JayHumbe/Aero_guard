"""
Health Risk Assessment Module for AeroGuard
Calculates health risk scores based on AQI levels and provides recommendations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RiskLevel(Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    VERY_HIGH = "very_high"
    SEVERE = "severe"
    HAZARDOUS = "hazardous"


@dataclass
class HealthRiskAssessment:
    """Data class for health risk assessment results."""
    risk_level: RiskLevel
    risk_score: float
    aqi_category: str
    health_effects: List[str]
    recommendations: List[str]
    sensitive_groups_warning: bool
    outdoor_activity_safe: bool


class HealthRiskAnalyzer:
    """Analyzes health risks based on air quality metrics."""
    
    AQI_THRESHOLDS = {
        'good': (0, 50),
        'moderate': (51, 100),
        'unhealthy_sensitive': (101, 150),
        'unhealthy': (151, 200),
        'very_unhealthy': (201, 300),
        'hazardous': (301, 500)
    }
    
    HEALTH_EFFECTS = {
        'good': ["Air quality is satisfactory", "No health impacts expected"],
        'moderate': ["Acceptable air quality", "Unusually sensitive people may experience symptoms"],
        'unhealthy_sensitive': ["Sensitive groups may experience health effects", "General public less likely affected"],
        'unhealthy': ["Everyone may begin to experience health effects", "Sensitive groups more seriously affected"],
        'very_unhealthy': ["Health alert: significant health effects for everyone", "Serious effects for sensitive groups"],
        'hazardous': ["Health emergency conditions", "Entire population likely to be affected"]
    }
    
    RECOMMENDATIONS = {
        'good': ["Enjoy outdoor activities", "Ideal conditions for exercise"],
        'moderate': ["Sensitive individuals should consider reducing prolonged outdoor exertion"],
        'unhealthy_sensitive': ["Children and elderly should limit outdoor activity", "Close windows if indoors"],
        'unhealthy': ["Everyone should reduce prolonged outdoor exertion", "Use air purifiers indoors", "Wear N95 masks outdoors"],
        'very_unhealthy': ["Avoid all outdoor activities", "Keep windows and doors closed", "Use HEPA air purifiers"],
        'hazardous': ["Stay indoors with air filtration", "Avoid all physical exertion", "Seek medical attention if experiencing symptoms"]
    }
    
    def __init__(self):
        self.pollutant_weights = {'pm25': 0.35, 'pm10': 0.20, 'o3': 0.20, 'no2': 0.15, 'so2': 0.05, 'co': 0.05}
    
    def get_aqi_category(self, aqi: int) -> str:
        """Determine AQI category from value."""
        for category, (low, high) in self.AQI_THRESHOLDS.items():
            if low <= aqi <= high:
                return category
        return 'hazardous' if aqi > 500 else 'good'
    
    def calculate_risk_score(self, aqi: int, pollutants: Optional[Dict[str, float]] = None) -> float:
        """Calculate composite risk score (0-100)."""
        base_score = min(aqi / 5, 100)
        if pollutants:
            pollutant_score = sum(self.pollutant_weights.get(k, 0) * min(v / 100, 1) * 100 
                                  for k, v in pollutants.items() if k in self.pollutant_weights)
            return 0.6 * base_score + 0.4 * pollutant_score
        return base_score
    
    def get_risk_level(self, risk_score: float) -> RiskLevel:
        """Determine risk level from score."""
        if risk_score < 20: return RiskLevel.LOW
        elif risk_score < 40: return RiskLevel.MODERATE
        elif risk_score < 60: return RiskLevel.HIGH
        elif risk_score < 80: return RiskLevel.VERY_HIGH
        elif risk_score < 90: return RiskLevel.SEVERE
        else: return RiskLevel.HAZARDOUS
    
    def assess_health_risk(self, aqi: int, pollutants: Optional[Dict[str, float]] = None) -> HealthRiskAssessment:
        """Complete health risk assessment for given air quality data."""
        category = self.get_aqi_category(aqi)
        risk_score = self.calculate_risk_score(aqi, pollutants)
        risk_level = self.get_risk_level(risk_score)
        
        return HealthRiskAssessment(
            risk_level=risk_level,
            risk_score=round(risk_score, 2),
            aqi_category=category.replace('_', ' ').title(),
            health_effects=self.HEALTH_EFFECTS.get(category, []),
            recommendations=self.RECOMMENDATIONS.get(category, []),
            sensitive_groups_warning=aqi > 100,
            outdoor_activity_safe=aqi <= 100
        )
    
    def get_sensitive_group_recommendations(self, aqi: int, groups: List[str]) -> Dict[str, List[str]]:
        """Get recommendations for specific sensitive groups."""
        group_recs = {
            'children': ["Keep children indoors during peak pollution", "Monitor for respiratory symptoms"],
            'elderly': ["Minimize outdoor activities", "Ensure medications are accessible"],
            'respiratory': ["Use prescribed inhalers as needed", "Avoid outdoor exercise"],
            'cardiovascular': ["Limit physical exertion", "Monitor heart rate and blood pressure"],
            'pregnant': ["Stay indoors when possible", "Use air purification"]
        }
        return {g: group_recs.get(g, []) for g in groups if g in group_recs} if aqi > 100 else {}
    
    def calculate_exposure_risk(self, aqi_values: List[int], hours: List[int]) -> Dict:
        """Calculate cumulative exposure risk from time series."""
        weighted_aqi = sum(a * h for a, h in zip(aqi_values, hours)) / sum(hours) if hours else 0
        total_hours = sum(hours)
        return {
            'weighted_average_aqi': round(weighted_aqi, 2),
            'total_exposure_hours': total_hours,
            'cumulative_risk_score': round(self.calculate_risk_score(int(weighted_aqi)) * total_hours / 24, 2),
            'assessment': self.assess_health_risk(int(weighted_aqi))
        }


def get_health_recommendations(aqi: int) -> Dict:
    """Quick function to get health recommendations for an AQI value."""
    analyzer = HealthRiskAnalyzer()
    assessment = analyzer.assess_health_risk(aqi)
    return {
        'risk_level': assessment.risk_level.value,
        'category': assessment.aqi_category,
        'effects': assessment.health_effects,
        'recommendations': assessment.recommendations,
        'outdoor_safe': assessment.outdoor_activity_safe
    }


if __name__ == "__main__":
    analyzer = HealthRiskAnalyzer()
    test_cases = [45, 85, 125, 175, 250, 350]
    
    for aqi in test_cases:
        assessment = analyzer.assess_health_risk(aqi)
        print(f"\nAQI: {aqi} -> {assessment.risk_level.value} (Score: {assessment.risk_score})")
        print(f"  Recommendations: {assessment.recommendations[0]}")
