"""
Export Presentation-Ready Visual Assets
Generates high-quality images for slides and demos.
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.visualization import (
    create_forecast_chart, create_risk_gauge,
    create_hourly_timeline, create_comparison_bars
)
from src.spatial import create_pollution_heatmap, SpatialInterpolator

# =============================================================================
# OUTPUT CONFIGURATION
# =============================================================================

OUTPUT_DIR = "outputs/presentation"
DPI = 300  # High resolution for presentations

# AQI Scenarios with typical PM2.5 values
SCENARIOS = {
    "good": {
        "name": "Good Air Quality",
        "base_pm25": 8,
        "color": "#00e400",
        "city": "London"
    },
    "moderate": {
        "name": "Moderate Air Quality",
        "base_pm25": 25,
        "color": "#ffff00",
        "city": "Los Angeles"
    },
    "sensitive": {
        "name": "Unhealthy for Sensitive Groups",
        "base_pm25": 45,
        "color": "#ff7e00",
        "city": "Beijing"
    },
    "unhealthy": {
        "name": "Unhealthy",
        "base_pm25": 120,
        "color": "#ff0000",
        "city": "Delhi"
    },
    "hazardous": {
        "name": "Hazardous",
        "base_pm25": 280,
        "color": "#7e0023",
        "city": "Delhi"
    }
}

# =============================================================================
# DATA GENERATORS
# =============================================================================

def generate_historical(base_pm25: float, hours: int = 24) -> pd.DataFrame:
    """Generate historical data for a scenario."""
    now = datetime.now()
    timestamps = [now - timedelta(hours=i) for i in range(hours, 0, -1)]
    
    values = []
    for i, ts in enumerate(timestamps):
        hour = ts.hour
        diurnal = 10 * np.sin((hour - 6) * np.pi / 12) if 6 <= hour <= 18 else -5
        noise = np.random.normal(0, base_pm25 * 0.1)
        val = max(1, base_pm25 + diurnal + noise)
        values.append(val)
    
    return pd.DataFrame({'timestamp': timestamps, 'pm25': values})


def generate_forecast(base_pm25: float, trend: str = "stable", hours: int = 6) -> pd.DataFrame:
    """Generate forecast data with trend."""
    now = datetime.now()
    timestamps = [now + timedelta(hours=i) for i in range(1, hours + 1)]
    
    values = []
    lower_ci = []
    upper_ci = []
    
    for i in range(hours):
        if trend == "rising":
            delta = i * 5
        elif trend == "falling":
            delta = -i * 4
        else:
            delta = 0
            
        noise = np.random.normal(0, 3)
        val = max(1, base_pm25 + delta + noise)
        values.append(val)
        lower_ci.append(max(0, val - 10 - i * 2))
        upper_ci.append(val + 10 + i * 2)
    
    return pd.DataFrame({
        'timestamp': timestamps,
        'pm25': values,
        'lower_ci': lower_ci,
        'upper_ci': upper_ci
    })


def generate_sensors(city: str, base_pm25: float) -> pd.DataFrame:
    """Generate sensor data for heatmap."""
    city_coords = {
        "Delhi": (28.6139, 77.2090),
        "Beijing": (39.9042, 116.4074),
        "Los Angeles": (34.0522, -118.2437),
        "London": (51.5074, -0.1278)
    }
    
    lat, lon = city_coords.get(city, (28.6139, 77.2090))
    
    np.random.seed(42)
    sensors = []
    names = ["Central", "North", "South", "East", "West", "Industrial", "Residential"]
    
    for name in names:
        s_lat = lat + np.random.uniform(-0.08, 0.08)
        s_lon = lon + np.random.uniform(-0.08, 0.08)
        pm25 = base_pm25 + np.random.uniform(-20, 30)
        
        sensors.append({
            'station': f"{city} {name}",
            'lat': s_lat,
            'lon': s_lon,
            'pm25': max(5, pm25)
        })
    
    return pd.DataFrame(sensors)


# =============================================================================
# EXPORT FUNCTIONS
# =============================================================================

def ensure_output_dir():
    """Create output directory if it doesn't exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"✓ Output directory: {OUTPUT_DIR}")


def export_forecast_chart(scenario_key: str, scenario: dict):
    """Export forecast chart for a scenario."""
    historical = generate_historical(scenario["base_pm25"])
    
    # Vary the trend based on scenario
    if scenario_key in ["good", "moderate"]:
        trend = "stable"
    elif scenario_key == "hazardous":
        trend = "rising"
    else:
        trend = "falling"
        
    forecast = generate_forecast(scenario["base_pm25"], trend)
    
    fig = create_forecast_chart(historical, forecast)
    fig.update_layout(
        title=f"PM2.5 Forecast - {scenario['name']}",
        width=1200,
        height=500
    )
    
    filepath = os.path.join(OUTPUT_DIR, f"forecast_{scenario_key}.png")
    fig.write_image(filepath, scale=2)  # 2x scale for high DPI
    print(f"  ✓ Saved: {filepath}")


def export_risk_gauge(scenario_key: str, scenario: dict):
    """Export risk gauge for a scenario."""
    pm25 = scenario["base_pm25"]
    
    # Use different thresholds to show variety
    thresholds = {
        "good": 12,
        "moderate": 35,
        "sensitive": 35,
        "unhealthy": 55,
        "hazardous": 55
    }
    
    fig = create_risk_gauge(pm25, thresholds[scenario_key])
    fig.update_layout(
        title=f"Current Air Quality - {scenario['name']}",
        width=600,
        height=500
    )
    
    filepath = os.path.join(OUTPUT_DIR, f"gauge_{scenario_key}.png")
    fig.write_image(filepath, scale=2)
    print(f"  ✓ Saved: {filepath}")


def export_timeline(scenario_key: str, scenario: dict):
    """Export hourly timeline for a scenario."""
    forecast = generate_forecast(scenario["base_pm25"])
    
    fig = create_hourly_timeline(forecast)
    fig.update_layout(
        title=f"6-Hour Outlook - {scenario['name']}",
        width=800,
        height=250
    )
    
    filepath = os.path.join(OUTPUT_DIR, f"timeline_{scenario_key}.png")
    fig.write_image(filepath, scale=2)
    print(f"  ✓ Saved: {filepath}")


def export_comparison(scenario_key: str, scenario: dict):
    """Export comparison bars for a scenario."""
    base = scenario["base_pm25"]
    
    # Create varied forecast values
    multipliers = {
        "good": (1.0, 1.1, 1.05),
        "moderate": (1.1, 1.2, 1.15),
        "sensitive": (0.9, 0.85, 0.8),
        "unhealthy": (1.15, 1.25, 1.3),
        "hazardous": (1.1, 1.2, 1.35)
    }
    
    m1, m3, m6 = multipliers[scenario_key]
    forecast_vals = {
        '1h': base * m1,
        '3h': base * m3,
        '6h': base * m6
    }
    
    fig = create_comparison_bars(base, forecast_vals)
    fig.update_layout(
        title=f"Short-term Trend - {scenario['name']}",
        width=600,
        height=350
    )
    
    filepath = os.path.join(OUTPUT_DIR, f"comparison_{scenario_key}.png")
    fig.write_image(filepath, scale=2)
    print(f"  ✓ Saved: {filepath}")


def export_heatmap(scenario_key: str, scenario: dict):
    """Export pollution heatmap as HTML (PNG requires selenium)."""
    city = scenario["city"]
    sensors = generate_sensors(city, scenario["base_pm25"])
    
    html = create_pollution_heatmap(sensors, city_name=city)
    
    filepath = os.path.join(OUTPUT_DIR, f"heatmap_{scenario_key}.html")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  ✓ Saved: {filepath}")


def export_all_visuals():
    """
    Generate all presentation-ready visuals.
    Creates high-res PNGs for 5 different AQI scenarios.
    """
    print("\n" + "="*60)
    print("🎨 AEROGUARD VISUAL ASSET GENERATOR")
    print("="*60 + "\n")
    
    ensure_output_dir()
    
    for key, scenario in SCENARIOS.items():
        print(f"\n📊 Generating: {scenario['name']}")
        print("-" * 40)
        
        try:
            export_forecast_chart(key, scenario)
            export_risk_gauge(key, scenario)
            export_timeline(key, scenario)
            export_comparison(key, scenario)
            export_heatmap(key, scenario)
        except Exception as e:
            print(f"  ⚠️ Error: {e}")
    
    print("\n" + "="*60)
    print(f"✅ All visuals saved to: {OUTPUT_DIR}/")
    print("="*60 + "\n")
    
    # Summary
    print("📁 Generated Files:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size = os.path.getsize(os.path.join(OUTPUT_DIR, f))
        print(f"   • {f} ({size/1024:.1f} KB)")


if __name__ == "__main__":
    export_all_visuals()
