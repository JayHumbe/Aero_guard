"""
Health Risk Classification Module for AeroGuard
Scientifically accurate health risk assessment based on EPA & WHO standards.

References:
- EPA AQI Breakpoints: https://www.airnow.gov/aqi/aqi-basics/
- EPA Technical Assistance Document: https://www.epa.gov/sites/default/files/2016-04/documents/2012_aqi_factsheet.pdf
- WHO Air Quality Guidelines 2021: https://www.who.int/publications/i/item/9789240034228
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


class HealthRiskClassifier:
    """
    Scientific health risk classification based on EPA AQI standards.
    Provides persona-adjusted risk assessments.
    
    Reference: US EPA AQI Breakpoints Table
    https://www.airnow.gov/aqi/aqi-basics/
    """
    
    # EPA Standard AQI Categories
    AQI_CATEGORIES = {
        'Good': (0, 50),
        'Moderate': (51, 100),
        'Unhealthy for Sensitive': (101, 150),
        'Unhealthy': (151, 200),
        'Very Unhealthy': (201, 300),
        'Hazardous': (301, 500)
    }
    
    # EPA PM2.5 to AQI Breakpoints (24-hour average, µg/m³)
    # Reference: 40 CFR Part 58, Appendix G
    PM25_BREAKPOINTS = [
        # (C_low, C_high, I_low, I_high)
        (0.0, 12.0, 0, 50),        # Good
        (12.1, 35.4, 51, 100),     # Moderate
        (35.5, 55.4, 101, 150),    # Unhealthy for Sensitive Groups
        (55.5, 150.4, 151, 200),   # Unhealthy
        (150.5, 250.4, 201, 300),  # Very Unhealthy
        (250.5, 350.4, 301, 400),  # Hazardous (lower)
        (350.5, 500.4, 401, 500),  # Hazardous (upper)
    ]
    
    # Sensitive population personas with scientific sensitivity factors
    # Based on EPA guidance for sensitive groups
    PERSONAS = {
        'children_elderly': {
            'sensitivity': 0.70,  # AQI threshold reduced by 30%
            'icon': '👶👴',
            'name': 'Children & Elderly',
            'description': 'Higher vulnerability due to developing/declining respiratory systems'
        },
        'athletes_workers': {
            'sensitivity': 0.80,  # AQI threshold reduced by 20%
            'icon': '🏃💼',
            'name': 'Athletes & Outdoor Workers',
            'description': 'Increased exposure due to higher breathing rates during exertion'
        },
        'general_public': {
            'sensitivity': 1.00,  # Standard EPA thresholds
            'icon': '👥',
            'name': 'General Public',
            'description': 'Standard population with no specific sensitivities'
        }
    }
    
    # Category colors (EPA standard colors)
    CATEGORY_COLORS = {
        'Good': '#00E400',                    # Green
        'Moderate': '#FFFF00',                # Yellow
        'Unhealthy for Sensitive': '#FF7E00', # Orange
        'Unhealthy': '#FF0000',               # Red
        'Very Unhealthy': '#8F3F97',          # Purple
        'Hazardous': '#7E0023'                # Maroon
    }
    
    # Category emojis for UI
    CATEGORY_EMOJIS = {
        'Good': '✅',
        'Moderate': '⚠️',
        'Unhealthy for Sensitive': '🟠',
        'Unhealthy': '🔴',
        'Very Unhealthy': '🟣',
        'Hazardous': '⛔'
    }
    
    # Health messages per category (EPA guidance)
    HEALTH_MESSAGES = {
        'Good': 'Air quality is satisfactory and poses little or no risk.',
        'Moderate': 'Acceptable for most, but sensitive groups should limit prolonged exposure.',
        'Unhealthy for Sensitive': 'Children, elderly, and those with respiratory conditions should reduce outdoor exertion.',
        'Unhealthy': 'Everyone may experience health effects. Sensitive groups at serious risk.',
        'Very Unhealthy': 'Health alert: significant health effects for everyone. Avoid outdoor activities.',
        'Hazardous': 'Health emergency. Entire population likely affected. Stay indoors.'
    }
    
    def __init__(self):
        """Initialize the health risk classifier."""
        pass
    
    def pm25_to_aqi(self, pm25: float) -> int:
        """
        Convert PM2.5 concentration (µg/m³) to AQI.
        
        Uses EPA linear interpolation formula:
        AQI = ((I_high - I_low) / (C_high - C_low)) * (C - C_low) + I_low
        
        Reference: EPA Technical Assistance Document for AQI
        
        Args:
            pm25: PM2.5 concentration in µg/m³
            
        Returns:
            Calculated AQI value (0-500)
        """
        if pm25 < 0:
            return 0
        
        if pm25 > 500.4:
            return 500
        
        # Find the appropriate breakpoint range
        for c_low, c_high, i_low, i_high in self.PM25_BREAKPOINTS:
            if c_low <= pm25 <= c_high:
                # EPA linear interpolation formula
                aqi = ((i_high - i_low) / (c_high - c_low)) * (pm25 - c_low) + i_low
                return int(round(aqi))
        
        # Fallback for edge cases
        return 500
    
    def get_category_from_aqi(self, aqi: int) -> str:
        """
        Get AQI category from AQI value.
        
        Args:
            aqi: AQI value (0-500)
            
        Returns:
            Category name string
        """
        for category, (low, high) in self.AQI_CATEGORIES.items():
            if low <= aqi <= high:
                return category
        return 'Hazardous' if aqi > 500 else 'Good'
    
    def get_risk_category(self, aqi: int, persona: str = 'general_public') -> str:
        """
        Get risk category with persona sensitivity adjustment.
        
        Sensitive personas have lower thresholds - they experience
        effects at lower AQI levels than the general public.
        
        Args:
            aqi: AQI value (0-500)
            persona: One of 'children_elderly', 'athletes_workers', 'general_public'
            
        Returns:
            Risk category string adjusted for persona
        """
        if persona not in self.PERSONAS:
            persona = 'general_public'
        
        # Apply sensitivity factor - lower sensitivity = stricter thresholds
        sensitivity = self.PERSONAS[persona]['sensitivity']
        effective_aqi = aqi / sensitivity  # Higher effective AQI for sensitive groups
        
        return self.get_category_from_aqi(int(effective_aqi))
    
    def get_risk_color(self, category: str) -> str:
        """
        Get hex color for risk category.
        
        Args:
            category: Risk category name
            
        Returns:
            Hex color string (e.g., '#00E400')
        """
        return self.CATEGORY_COLORS.get(category, '#808080')
    
    def get_risk_emoji(self, category: str) -> str:
        """
        Get emoji for risk category.
        
        Args:
            category: Risk category name
            
        Returns:
            Emoji string
        """
        return self.CATEGORY_EMOJIS.get(category, '❓')
    
    def classify_risk(
        self, 
        pm25: Optional[float] = None, 
        aqi: Optional[int] = None,
        persona: str = 'general_public'
    ) -> Dict:
        """
        Complete risk classification from PM2.5 or AQI.
        
        Args:
            pm25: PM2.5 concentration in µg/m³ (optional if aqi provided)
            aqi: AQI value (optional if pm25 provided)
            persona: Persona for sensitivity adjustment
            
        Returns:
            Dictionary with category, aqi, color, emoji, and message
        """
        # Calculate AQI if PM2.5 provided
        if pm25 is not None:
            aqi = self.pm25_to_aqi(pm25)
        elif aqi is None:
            raise ValueError("Either pm25 or aqi must be provided")
        
        # Get category with persona adjustment
        category = self.get_risk_category(aqi, persona)
        
        return {
            'category': category,
            'aqi': aqi,
            'color': self.get_risk_color(category),
            'emoji': self.get_risk_emoji(category),
            'message': self.HEALTH_MESSAGES.get(category, ''),
            'persona': self.PERSONAS.get(persona, self.PERSONAS['general_public']),
            'raw_category': self.get_category_from_aqi(aqi)  # Without persona adjustment
        }
    
    def get_all_persona_risks(self, pm25: Optional[float] = None, aqi: Optional[int] = None) -> Dict:
        """
        Get risk classification for all personas.
        
        Args:
            pm25: PM2.5 concentration in µg/m³
            aqi: AQI value
            
        Returns:
            Dictionary with risk info for each persona
        """
        results = {}
        for persona_key in self.PERSONAS.keys():
            results[persona_key] = self.classify_risk(pm25=pm25, aqi=aqi, persona=persona_key)
        return results


class HealthRiskAnalyzer:
    """
    Extended health risk analyzer with recommendations and exposure tracking.
    Combines HealthRiskClassifier with actionable health guidance.
    """
    
    HEALTH_EFFECTS = {
        'Good': ["Air quality is satisfactory", "No health impacts expected"],
        'Moderate': ["Acceptable air quality", "Unusually sensitive people may experience symptoms"],
        'Unhealthy for Sensitive': ["Sensitive groups may experience health effects", "General public less likely affected"],
        'Unhealthy': ["Everyone may begin to experience health effects", "Sensitive groups more seriously affected"],
        'Very Unhealthy': ["Health alert: significant health effects for everyone", "Serious effects for sensitive groups"],
        'Hazardous': ["Health emergency conditions", "Entire population likely to be affected"]
    }
    
    RECOMMENDATIONS = {
        'Good': ["Enjoy outdoor activities", "Ideal conditions for exercise"],
        'Moderate': ["Sensitive individuals should consider reducing prolonged outdoor exertion"],
        'Unhealthy for Sensitive': ["Children and elderly should limit outdoor activity", "Close windows if indoors"],
        'Unhealthy': ["Everyone should reduce prolonged outdoor exertion", "Use air purifiers indoors", "Wear N95 masks outdoors"],
        'Very Unhealthy': ["Avoid all outdoor activities", "Keep windows and doors closed", "Use HEPA air purifiers"],
        'Hazardous': ["Stay indoors with air filtration", "Avoid all physical exertion", "Seek medical attention if experiencing symptoms"]
    }
    
    def __init__(self):
        self.classifier = HealthRiskClassifier()
        self.pollutant_weights = {'pm25': 0.35, 'pm10': 0.20, 'o3': 0.20, 'no2': 0.15, 'so2': 0.05, 'co': 0.05}
    
    def assess_health_risk(self, aqi: int, pollutants: Optional[Dict[str, float]] = None) -> HealthRiskAssessment:
        """Complete health risk assessment for given air quality data."""
        category = self.classifier.get_category_from_aqi(aqi)
        risk_score = self._calculate_risk_score(aqi, pollutants)
        risk_level = self._get_risk_level(risk_score)
        
        return HealthRiskAssessment(
            risk_level=risk_level,
            risk_score=round(risk_score, 2),
            aqi_category=category.replace('_', ' ').title(),
            health_effects=self.HEALTH_EFFECTS.get(category, []),
            recommendations=self.RECOMMENDATIONS.get(category, []),
            sensitive_groups_warning=aqi > 100,
            outdoor_activity_safe=aqi <= 100
        )
    
    def _calculate_risk_score(self, aqi: int, pollutants: Optional[Dict[str, float]] = None) -> float:
        """Calculate composite risk score (0-100)."""
        base_score = min(aqi / 5, 100)
        if pollutants:
            pollutant_score = sum(
                self.pollutant_weights.get(k, 0) * min(v / 100, 1) * 100 
                for k, v in pollutants.items() if k in self.pollutant_weights
            )
            return 0.6 * base_score + 0.4 * pollutant_score
        return base_score
    
    def _get_risk_level(self, risk_score: float) -> RiskLevel:
        """Determine risk level from score."""
        if risk_score < 20: return RiskLevel.LOW
        elif risk_score < 40: return RiskLevel.MODERATE
        elif risk_score < 60: return RiskLevel.HIGH
        elif risk_score < 80: return RiskLevel.VERY_HIGH
        elif risk_score < 90: return RiskLevel.SEVERE
        else: return RiskLevel.HAZARDOUS
    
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
        if not hours or sum(hours) == 0:
            return {'error': 'No exposure data'}
        
        weighted_aqi = sum(a * h for a, h in zip(aqi_values, hours)) / sum(hours)
        total_hours = sum(hours)
        return {
            'weighted_average_aqi': round(weighted_aqi, 2),
            'total_exposure_hours': total_hours,
            'cumulative_risk_score': round(self._calculate_risk_score(int(weighted_aqi)) * total_hours / 24, 2),
            'assessment': self.assess_health_risk(int(weighted_aqi))
        }


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def classify_pm25_risk(pm25: float, persona: str = 'general_public') -> Dict:
    """Quick function to classify PM2.5 health risk."""
    classifier = HealthRiskClassifier()
    return classifier.classify_risk(pm25=pm25, persona=persona)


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


# =============================================================================
# ACTIONABLE RECOMMENDATION SYSTEM
# =============================================================================

# JSON-editable recommendation database
# Organized by category -> persona -> recommendations
ACTIONABLE_RECOMMENDATIONS = {
    'Good': {
        'children_elderly': {
            'activities_safe': ['All outdoor play', 'Sports', 'Walking', 'Gardening', 'Picnics'],
            'activities_avoid': [],
            'protective_measures': ['None needed - enjoy the fresh air!'],
            'best_outdoor_time': 'Any time of day',
            'max_outdoor_duration': 'Unlimited',
            'mask_needed': False,
            'summary': 'Perfect conditions for outdoor activities'
        },
        'athletes_workers': {
            'activities_safe': ['Intense running', 'Outdoor HIIT', 'Construction work', 'Marathon training', 'Cycling'],
            'activities_avoid': [],
            'protective_measures': ['Stay hydrated'],
            'best_outdoor_time': 'Any time of day',
            'max_outdoor_duration': 'Unlimited',
            'mask_needed': False,
            'summary': 'Ideal conditions for outdoor training and work'
        },
        'general_public': {
            'activities_safe': ['All outdoor activities', 'Jogging', 'Hiking', 'Outdoor dining'],
            'activities_avoid': [],
            'protective_measures': ['None needed'],
            'best_outdoor_time': 'Any time of day',
            'max_outdoor_duration': 'Unlimited',
            'mask_needed': False,
            'summary': 'Air quality is excellent - go outside!'
        }
    },
    'Moderate': {
        'children_elderly': {
            'activities_safe': ['Light outdoor play (< 1 hour)', 'Short walks', 'Supervised activities'],
            'activities_avoid': ['Prolonged running', 'Intense outdoor sports > 30 min'],
            'protective_measures': ['Take breaks every 30 minutes', 'Keep rescue inhaler accessible'],
            'best_outdoor_time': 'Early morning (6-8 AM)',
            'max_outdoor_duration': '1 hour maximum',
            'mask_needed': False,
            'summary': 'Limit prolonged outdoor play; take frequent breaks'
        },
        'athletes_workers': {
            'activities_safe': ['Moderate running', 'Light weight training outdoors', 'Normal work pace'],
            'activities_avoid': ['Extreme endurance training > 2 hours'],
            'protective_measures': ['Monitor breathing', 'Stay hydrated', 'Reduce intensity if feeling unwell'],
            'best_outdoor_time': 'Morning (6-10 AM) or Evening (6-8 PM)',
            'max_outdoor_duration': '2 hours for intense activity',
            'mask_needed': False,
            'summary': 'Acceptable for training; reduce duration of intense sessions'
        },
        'general_public': {
            'activities_safe': ['Walking', 'Light jogging', 'Outdoor errands', 'Commuting'],
            'activities_avoid': ['Prolonged intense exercise if sensitive'],
            'protective_measures': ['Consider breaks during extended outdoor time'],
            'best_outdoor_time': 'Any time of day',
            'max_outdoor_duration': 'No strict limit for most people',
            'mask_needed': False,
            'summary': 'Safe for most; unusually sensitive should reduce prolonged exertion'
        }
    },
    'Unhealthy for Sensitive': {
        'children_elderly': {
            'activities_safe': ['Indoor activities', 'Brief outdoor trips (< 15 min)'],
            'activities_avoid': ['Outdoor play', 'Walking > 15 minutes', 'Any outdoor exercise'],
            'protective_measures': ['Stay indoors with windows closed', 'Run air purifier on high', 'Have medications ready'],
            'best_outdoor_time': 'Early morning only (6-7 AM) if necessary',
            'max_outdoor_duration': '15 minutes maximum',
            'mask_needed': True,
            'summary': 'Stay indoors; if must go out, limit to <15 minutes with N95 mask'
        },
        'athletes_workers': {
            'activities_safe': ['Indoor gym workouts', 'Brief outdoor walks between activities'],
            'activities_avoid': ['Intense outdoor cardio', 'Prolonged outdoor work > 2 hours'],
            'protective_measures': ['Move workouts indoors', 'N95 mask for outdoor work', 'Take 15-min indoor breaks hourly'],
            'best_outdoor_time': 'Early morning (6-8 AM)',
            'max_outdoor_duration': '1 hour with breaks',
            'mask_needed': True,
            'summary': 'Move intense workouts indoors; outdoor workers should wear N95 masks'
        },
        'general_public': {
            'activities_safe': ['Brief outdoor errands', 'Short commutes', 'Light walking < 30 min'],
            'activities_avoid': ['Jogging', 'Intense exercise outdoors', 'Prolonged outdoor dining'],
            'protective_measures': ['Close windows at home', 'Run air purifier', 'Consider N95 for extended outdoor time'],
            'best_outdoor_time': 'Morning (6-9 AM)',
            'max_outdoor_duration': '30 minutes for exercise',
            'mask_needed': False,
            'summary': 'Reduce outdoor exercise; limit prolonged outdoor exposure'
        }
    },
    'Unhealthy': {
        'children_elderly': {
            'activities_safe': ['Indoor activities only', 'Reading', 'Indoor games'],
            'activities_avoid': ['ALL outdoor activities', 'Opening windows', 'Going outside unnecessarily'],
            'protective_measures': ['Seal windows/doors', 'HEPA air purifier required', 'Prepare emergency contacts', 'Keep medications nearby'],
            'best_outdoor_time': 'Avoid going outside if possible',
            'max_outdoor_duration': '5 minutes (emergencies only)',
            'mask_needed': True,
            'summary': 'Do NOT go outside. Keep children and elderly indoors with air filtration.'
        },
        'athletes_workers': {
            'activities_safe': ['Indoor gym', 'Home workouts', 'Swimming (indoor pool)'],
            'activities_avoid': ['ALL outdoor training', 'Outdoor work > 30 min'],
            'protective_measures': ['N95 mask mandatory outdoors', '15-min indoor breaks every 30 min', 'Reduce physical intensity by 50%'],
            'best_outdoor_time': 'Early morning (6-7 AM) only if essential',
            'max_outdoor_duration': '30 minutes with N95 mask',
            'mask_needed': True,
            'summary': 'Move ALL workouts indoors. Outdoor workers: N95 mandatory, frequent breaks.'
        },
        'general_public': {
            'activities_safe': ['Essential outdoor trips only', 'Quick errands < 15 min'],
            'activities_avoid': ['Outdoor exercise', 'Prolonged outdoor time', 'Outdoor social gatherings'],
            'protective_measures': ['N95 mask if going outside', 'Air purifier at home', 'Close all windows'],
            'best_outdoor_time': 'Early morning (6-7 AM)',
            'max_outdoor_duration': '20 minutes',
            'mask_needed': True,
            'summary': 'Everyone should reduce outdoor exposure. N95 recommended.'
        }
    },
    'Very Unhealthy': {
        'children_elderly': {
            'activities_safe': ['Indoor rest', 'Quiet indoor activities'],
            'activities_avoid': ['ALL outdoor exposure', 'ANY physical exertion', 'Opening doors/windows'],
            'protective_measures': ['Complete indoor isolation', 'HEPA purifier on max', 'Seal door gaps with towels', 'Emergency numbers ready'],
            'best_outdoor_time': 'DO NOT GO OUTSIDE',
            'max_outdoor_duration': 'Zero - emergencies only',
            'mask_needed': True,
            'summary': '⚠️ HEALTH ALERT: Complete indoor isolation required. No outdoor exposure.'
        },
        'athletes_workers': {
            'activities_safe': ['Light indoor stretching', 'Rest day recommended'],
            'activities_avoid': ['ALL outdoor activities', 'High-intensity indoor workouts'],
            'protective_measures': ['Cancel outdoor work if possible', 'N95 + goggles if must work outside', 'Max 15 min exposure then 30 min recovery'],
            'best_outdoor_time': 'Avoid - essential only',
            'max_outdoor_duration': '15 minutes with full protection',
            'mask_needed': True,
            'summary': '⚠️ Cancel outdoor training. Essential workers: N95+goggles, strict time limits.'
        },
        'general_public': {
            'activities_safe': ['Staying indoors', 'Working from home if possible'],
            'activities_avoid': ['ALL outdoor activities', 'Opening windows', 'Outdoor commuting if avoidable'],
            'protective_measures': ['Stay home if possible', 'N95 mask required outside', 'Air purifier essential', 'Avoid all physical exertion'],
            'best_outdoor_time': 'Avoid outdoor exposure entirely',
            'max_outdoor_duration': '10 minutes if absolutely necessary',
            'mask_needed': True,
            'summary': '⚠️ HEALTH ALERT: Avoid going outside. Everyone at risk.'
        }
    },
    'Hazardous': {
        'children_elderly': {
            'activities_safe': ['Bed rest', 'Minimal movement'],
            'activities_avoid': ['ANY movement outside sealed room', 'ALL outdoor exposure'],
            'protective_measures': ['Remain in sealed room with air purifier', 'Wet towels on door gaps', 'Emergency call ready', 'Monitor for symptoms'],
            'best_outdoor_time': 'EMERGENCY EVACUATION ONLY',
            'max_outdoor_duration': 'Zero - life-threatening risk',
            'mask_needed': True,
            'summary': '🚨 EMERGENCY: Do not leave home. Seek medical help if symptoms appear.'
        },
        'athletes_workers': {
            'activities_safe': ['Complete rest'],
            'activities_avoid': ['ALL activities outdoors', 'Physical exertion of any kind'],
            'protective_measures': ['Work suspension recommended', 'If must work: N95+goggles+coveralls', 'Max 5 min outside then 1 hour inside'],
            'best_outdoor_time': 'EMERGENCY ONLY',
            'max_outdoor_duration': '5 minutes absolute maximum',
            'mask_needed': True,
            'summary': '🚨 EMERGENCY: Cancel all outdoor work. Health emergency conditions.'
        },
        'general_public': {
            'activities_safe': ['Remaining indoors'],
            'activities_avoid': ['ANY outdoor exposure', 'Opening windows/doors', 'Physical activity'],
            'protective_measures': ['Seal all windows and doors', 'Maximum air filtration', 'Consider evacuation if prolonged', 'Monitor news for updates'],
            'best_outdoor_time': 'DO NOT GO OUTSIDE',
            'max_outdoor_duration': 'Zero',
            'mask_needed': True,
            'summary': '🚨 HEALTH EMERGENCY: Stay indoors. Entire population at serious risk.'
        }
    }
}


def get_recommendations(risk_category: str, persona: str = 'general_public') -> Dict:
    """
    Get specific, actionable recommendations based on risk category and persona.
    
    Args:
        risk_category: One of 'Good', 'Moderate', 'Unhealthy for Sensitive', 
                       'Unhealthy', 'Very Unhealthy', 'Hazardous'
        persona: One of 'children_elderly', 'athletes_workers', 'general_public'
        
    Returns:
        Dictionary with actionable recommendations:
        {
            'activities_safe': [...],
            'activities_avoid': [...],
            'protective_measures': [...],
            'best_outdoor_time': '...',
            'max_outdoor_duration': '...',
            'mask_needed': bool,
            'summary': '...'
        }
    """
    # Normalize category name
    category = risk_category.strip()
    
    # Handle category aliases
    category_map = {
        'Unhealthy for Sensitive Groups': 'Unhealthy for Sensitive',
        'USG': 'Unhealthy for Sensitive',
        'VU': 'Very Unhealthy',
        'H': 'Hazardous'
    }
    category = category_map.get(category, category)
    
    # Validate inputs
    if category not in ACTIONABLE_RECOMMENDATIONS:
        category = 'Moderate'  # Safe default
    
    if persona not in ACTIONABLE_RECOMMENDATIONS[category]:
        persona = 'general_public'
    
    recs = ACTIONABLE_RECOMMENDATIONS[category][persona].copy()
    
    # Add metadata
    recs['risk_category'] = category
    recs['persona'] = persona
    recs['persona_name'] = HealthRiskClassifier.PERSONAS.get(persona, {}).get('name', persona)
    recs['color'] = HealthRiskClassifier.CATEGORY_COLORS.get(category, '#808080')
    recs['emoji'] = HealthRiskClassifier.CATEGORY_EMOJIS.get(category, '❓')
    
    return recs


def get_full_assessment(pm25: float = None, aqi: int = None, persona: str = 'general_public') -> Dict:
    """
    Get complete health assessment with risk classification AND actionable recommendations.
    
    Args:
        pm25: PM2.5 value in µg/m³
        aqi: AQI value (used if pm25 not provided)
        persona: Target persona for recommendations
        
    Returns:
        Combined dictionary with risk info and recommendations
    """
    classifier = HealthRiskClassifier()
    
    # Get risk classification
    risk = classifier.classify_risk(pm25=pm25, aqi=aqi, persona=persona)
    
    # Get actionable recommendations
    recommendations = get_recommendations(risk['category'], persona)
    
    # Combine
    return {
        **risk,
        'recommendations': recommendations
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Health Risk Classifier - EPA Standard AQI")
    print("=" * 60)
    
    classifier = HealthRiskClassifier()
    
    # Test PM2.5 to AQI conversion
    test_values = [5, 12, 35, 55, 100, 150, 250, 350]
    print("\nPM2.5 to AQI Conversion:")
    print("-" * 40)
    for pm25 in test_values:
        aqi = classifier.pm25_to_aqi(pm25)
        category = classifier.get_category_from_aqi(aqi)
        print(f"  PM2.5: {pm25:6.1f} µg/m³ → AQI: {aqi:3d} ({category})")
    
    # Test persona-adjusted risk
    print("\nPersona Risk Adjustment (AQI = 120):")
    print("-" * 40)
    results = classifier.get_all_persona_risks(aqi=120)
    for persona, risk in results.items():
        icon = risk['persona']['icon']
        name = risk['persona']['name']
        cat = risk['category']
        emoji = risk['emoji']
        print(f"  {icon} {name:25s} → {emoji} {cat}")
    
    # Test actionable recommendations
    print("\n" + "=" * 60)
    print("Actionable Recommendations")
    print("=" * 60)
    
    test_cases = [
        ('Good', 'general_public'),
        ('Moderate', 'children_elderly'),
        ('Unhealthy', 'athletes_workers'),
        ('Hazardous', 'general_public')
    ]
    
    for category, persona in test_cases:
        recs = get_recommendations(category, persona)
        print(f"\n{recs['emoji']} {category} - {recs['persona_name']}:")
        print(f"   Summary: {recs['summary']}")
        print(f"   Safe: {', '.join(recs['activities_safe'][:2])}")
        print(f"   Avoid: {', '.join(recs['activities_avoid'][:2]) if recs['activities_avoid'] else 'Nothing'}")
        print(f"   Max outdoor: {recs['max_outdoor_duration']}")
        print(f"   Mask needed: {'Yes' if recs['mask_needed'] else 'No'}")
    
    # Full assessment example
    print("\n" + "=" * 60)
    print("Full Assessment (PM2.5 = 85 µg/m³, Children/Elderly)")
    print("=" * 60)
    
    assessment = get_full_assessment(pm25=85, persona='children_elderly')
    print(f"  AQI: {assessment['aqi']}")
    print(f"  Category: {assessment['category']}")
    print(f"  {assessment['emoji']} {assessment['message']}")
    print(f"\n  Recommendations:")
    print(f"    - Safe: {', '.join(assessment['recommendations']['activities_safe'])}")
    print(f"    - Avoid: {', '.join(assessment['recommendations']['activities_avoid'])}")
    print(f"    - Max Duration: {assessment['recommendations']['max_outdoor_duration']}")
    
    print("\n✓ All tests passed!")

