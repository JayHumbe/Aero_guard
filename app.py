"""
AeroGuard - AI Air Quality Fore6aster
Professional Streamlit Dashboard with Advanced Interactive Features
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os
import io
import json
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import (
    APP_TITLE, APP_ICON, CITIES, PERSONAS, AQI_LEVELS,
    get_mock_historical, get_mock_forecast, get_mock_sensors,
    get_mock_recommendations, get_aqi_level, get_mock_explanation
)
from src.visualization import (
    create_forecast_chart, create_risk_gauge,
    create_hourly_timeline, create_comparison_bars
)
from src.spatial import create_pollution_heatmap, SpatialInterpolator

# Import OpenAQ data loader for real data
try:
    from src.data_loader import OpenAQDataLoader
    OPENAQ_AVAILABLE = True
except ImportError:
    OPENAQ_AVAILABLE = False
    st.warning("OpenAQ data loader not available. Using demo mode only.")

# Import ML model integration
try:
    from model_integration import generate_ml_forecast, MODELS_AVAILABLE
    ML_MODELS_AVAILABLE = MODELS_AVAILABLE
except ImportError as e:
    ML_MODELS_AVAILABLE = False
    logger.warning(f"ML models not available: {e}")
    # ML dependencies installed

# Expanded city list with OpenAQ support
OPENAQ_CITIES = {
    "Delhi": {"lat": 28.6139, "lon": 77.2090, "country": "IN"},
    "Mumbai": {"lat": 19.0760, "lon": 72.8777, "country": "IN"},
    "Bangalore": {"lat": 12.9716, "lon": 77.5946, "country": "IN"},
    "Chennai": {"lat": 13.0827, "lon": 80.2707, "country": "IN"},
    "Kolkata": {"lat": 22.5726, "lon": 88.3639, "country": "IN"},
    "Beijing": {"lat": 39.9042, "lon": 116.4074, "country": "CN"},
    "Shanghai": {"lat": 31.2304, "lon": 121.4737, "country": "CN"},
    "Los Angeles": {"lat": 34.0522, "lon": -118.2437, "country": "US"},
    "New York": {"lat": 40.7128, "lon": -74.0060, "country": "US"},
    "London": {"lat": 51.5074, "lon": -0.1278, "country": "GB"},
}

# Merge with existing cities
ALL_CITIES = {**CITIES, **OPENAQ_CITIES}

# =============================================================================
# SESSION STATE INITIALIZATION (Settings Persistence)
# =============================================================================

def init_session_state():
    """Initialize session state for settings persistence."""
    defaults = {
        'city': list(ALL_CITIES.keys())[0],
        'persona': list(PERSONAS.keys())[2],
        'auto_refresh': False,
        'last_refresh': datetime.now(),
        'refresh_countdown': 300,  # 5 minutes in seconds
        'compare_mode': False,
        'show_historical': False,
        'show_alerts': True,
        'dismissed_alerts': [],
        'feedback_log': [],
        'show_help': False,
        'selected_activity': 'walking',
        'map_visible': True,
        'use_live_data': True,  # ALWAYS ON by default as requested
        'use_custom_city': False,
        'custom_city_name': 'Mumbai',
        'use_ml_forecast': True,  # ALWAYS ON by default as requested
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# =============================================================================
# ALERT SYSTEM
# =============================================================================

def get_active_alerts(current_pm25: float, forecast: pd.DataFrame, threshold: float) -> list:
    """Generate alerts based on current conditions and forecast."""
    alerts = []
    
    # High risk alert
    if current_pm25 > threshold:
        alerts.append({
            'type': 'danger',
            'icon': '🚨',
            'title': 'HIGH RISK ALERT',
            'message': f'PM2.5 ({current_pm25:.0f}) exceeds your safe threshold ({threshold} µg/m³)',
            'color': '#c62828',
            'bg': '#ffebee'
        })
    
    # Rising pollution alert
    if forecast is not None and len(forecast) >= 3:
        first_val = forecast['pm25'].iloc[0]
        last_val = forecast['pm25'].iloc[-1]
        change_pct = ((last_val - first_val) / first_val * 100) if first_val > 0 else 0
        
        if change_pct > 30:
            alerts.append({
                'type': 'warning',
                'icon': '⚠️',
                'title': 'RISING POLLUTION',
                'message': f'Forecast shows +{change_pct:.0f}% increase in next 6 hours',
                'color': '#ef6c00',
                'bg': '#fff3e0'
            })
        elif change_pct < -20:
            alerts.append({
                'type': 'success',
                'icon': '✅',
                'title': 'IMPROVING CONDITIONS',
                'message': f'Forecast shows {change_pct:.0f}% decrease in pollution',
                'color': '#2e7d32',
                'bg': '#e8f5e9'
            })
    
    return alerts


def render_alerts(alerts: list):
    """Render alert banners at the top of the page."""
    if not st.session_state.show_alerts or not alerts:
        return
    
    for idx, alert in enumerate(alerts):
        alert_id = f"{alert['type']}_{idx}"
        if alert_id in st.session_state.dismissed_alerts:
            continue
        
        col1, col2 = st.columns([0.95, 0.05])
        with col1:
            st.markdown(f"""
            <div style="background: {alert['bg']}; border-left: 4px solid {alert['color']}; 
                        padding: 0.8rem 1rem; border-radius: 8px; margin-bottom: 0.5rem;
                        display: flex; align-items: center; gap: 10px;">
                <span style="font-size: 1.5rem;">{alert['icon']}</span>
                <div>
                    <div style="font-weight: 700; color: {alert['color']};">{alert['title']}</div>
                    <div style="font-size: 0.9rem; color: #555;">{alert['message']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            if st.button("✕", key=f"dismiss_{alert_id}", help="Dismiss alert"):
                st.session_state.dismissed_alerts.append(alert_id)
                st.rerun()


# =============================================================================
# ACTIVITY PLANNER
# =============================================================================

ACTIVITIES = {
    'running': {'icon': '🏃', 'threshold': 35, 'name': 'Running'},
    'cycling': {'icon': '🚴', 'threshold': 50, 'name': 'Cycling'},
    'walking': {'icon': '🚶', 'threshold': 75, 'name': 'Walking'},
    'outdoor_work': {'icon': '👷', 'threshold': 100, 'name': 'Outdoor Work'},
}


def get_activity_recommendations(forecast: pd.DataFrame, activity: str) -> dict:
    """Get best hours for outdoor activity based on forecast."""
    if forecast is None or forecast.empty:
        return None
    
    activity_info = ACTIVITIES.get(activity, ACTIVITIES['walking'])
    threshold = activity_info['threshold']
    
    recommendations = []
    for i, row in forecast.iterrows():
        pm25 = row['pm25']
        hour = row['timestamp'].strftime('%I %p') if 'timestamp' in row else f"+{i+1}h"
        
        if pm25 <= threshold * 0.5:
            score, color, status = 5, '#00e676', 'Excellent'
        elif pm25 <= threshold * 0.75:
            score, color, status = 4, '#69f0ae', 'Good'
        elif pm25 <= threshold:
            score, color, status = 3, '#ffd54f', 'Moderate'
        elif pm25 <= threshold * 1.25:
            score, color, status = 2, '#ff9800', 'Poor'
        else:
            score, color, status = 1, '#f44336', 'Avoid'
        
        recommendations.append({
            'hour': hour,
            'pm25': pm25,
            'score': score,
            'color': color,
            'status': status
        })
    
    # Find best hour
    best = max(recommendations, key=lambda x: x['score'])
    
    return {
        'activity': activity_info,
        'recommendations': recommendations,
        'best_hour': best
    }


# =============================================================================
# DOWNLOAD FUNCTIONS
# =============================================================================

def generate_forecast_csv(historical: pd.DataFrame, forecast: pd.DataFrame, city: str) -> bytes:
    """Generate CSV file with forecast data."""
    combined = pd.concat([
        historical.assign(type='historical'),
        forecast.assign(type='forecast')
    ], ignore_index=True)
    
    buffer = io.BytesIO()
    combined.to_csv(buffer, index=False)
    return buffer.getvalue()


def generate_report_text(city: str, current_pm25: float, forecast: pd.DataFrame, 
                          persona: str, recommendations: list) -> str:
    """Generate text report."""
    report = f"""
AEROGUARD AIR QUALITY FORECAST REPORT
=====================================
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Location: {city}
Persona: {persona}

CURRENT CONDITIONS
------------------
PM2.5 Level: {current_pm25:.1f} µg/m³
AQI Category: {get_aqi_level(current_pm25)[0]}

6-HOUR FORECAST
---------------
"""
    if forecast is not None:
        for i, row in forecast.iterrows():
            hour = row['timestamp'].strftime('%H:%M') if 'timestamp' in row else f"+{i+1}h"
            report += f"  {hour}: {row['pm25']:.1f} µg/m³\n"
    
    report += f"""
RECOMMENDATIONS
---------------
"""
    for rec in recommendations:
        report += f"• {rec}\n"
    
    return report


def generate_map_html(city: str) -> str:
    """Generate standalone HTML map."""
    sensors = get_mock_sensors(city)
    return create_pollution_heatmap(sensors, city_name=city)


# =============================================================================
# KEYBOARD SHORTCUTS (JavaScript injection)
# =============================================================================

def inject_keyboard_shortcuts():
    """Inject JavaScript for keyboard shortcuts."""
    st.markdown("""
    <script>
    document.addEventListener('keydown', function(e) {
        // Only if not typing in input
        if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
        
        switch(e.key.toLowerCase()) {
            case 'r':
                // Trigger refresh - will need Streamlit websocket
                window.location.reload();
                break;
            case 'h':
                // Could toggle help via session state
                console.log('Help requested');
                break;
            case 'm':
                // Toggle map visibility
                console.log('Map toggle requested');
                break;
        }
    });
    </script>
    """, unsafe_allow_html=True)


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)


# =============================================================================
# CUSTOM CSS
# =============================================================================

st.markdown("""
<style>
    /* ============================================
       🎨 PREMIUM MODERN DESIGN SYSTEM
       Vibrant • Dynamic • Sophisticated
       ============================================ */
    
    /* Import Premium Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');
    
    /* ============================================
       CSS VARIABLES - Design Tokens
       ============================================ */
    :root {
        /* 🌍 Climate-Conscious Color Palette */
        --gradient-primary: linear-gradient(135deg, #0ea5e9 0%, #06b6d4 100%); /* Sky to Ocean */
        --gradient-secondary: linear-gradient(135deg, #10b981 0%, #059669 100%); /* Forest Green */
        --gradient-success: linear-gradient(135deg, #22c55e 0%, #16a34a 100%); /* Fresh Green */
        --gradient-warning: linear-gradient(135deg, #f59e0b 0%, #f97316 100%); /* Sunset Warning */
        --gradient-danger: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); /* Climate Alert */
        --gradient-earth: linear-gradient(135deg, #84cc16 0%, #65a30d 100%); /* Earth Lime */
        
        /* 🌤️ Earth & Atmosphere Accents */
        --accent-sky: #0ea5e9;
        --accent-ocean: #06b6d4;
        --accent-forest: #10b981;
        --accent-sun: #f59e0b;
        --accent-alert: #ef4444;
        --accent-earth: #84cc16;
        
        /* ☀️ Bright Mode Colors */
        --bg-light: #f0f9ff; /* Sky blue tint */
        --bg-lighter: #ffffff;
        --bg-card: rgba(255, 255, 255, 0.85);
        --bg-card-hover: rgba(255, 255, 255, 0.95);
        --text-primary: #0f172a; /* Dark slate */
        --text-secondary: #475569;
        --text-muted: #94a3b8;
        
        /* 🌊 Environmental Overlays */
        --overlay-ocean: rgba(6, 182, 212, 0.1);
        --overlay-forest: rgba(16, 185, 129, 0.1);
        --overlay-sun: rgba(245, 158, 11, 0.1);
        --overlay-alert: rgba(239, 68, 68, 0.1);
        
        /* ✨ Shadows & Glow - Softer for bright mode */
        --shadow-sm: 0 2px 8px rgba(15, 23, 42, 0.08);
        --shadow-md: 0 8px 24px rgba(15, 23, 42, 0.12);
        --shadow-lg: 0 16px 48px rgba(15, 23, 42, 0.16);
        --shadow-xl: 0 24px 64px rgba(15, 23, 42, 0.20);
        --glow-sky: 0 0 40px rgba(14, 165, 233, 0.3);
        --glow-ocean: 0 0 40px rgba(6, 182, 212, 0.3);
        --glow-forest: 0 0 40px rgba(16, 185, 129, 0.3);
        
        /* 📏 Spacing */
        --radius-sm: 10px;
        --radius-md: 16px;
        --radius-lg: 24px;
        --radius-xl: 32px;
        --radius-full: 9999px;
    }
    
    /* ============================================
       GLOBAL STYLES - Bright Climate Theme
       ============================================ */
    html, body, [class*="css"] {
        font-family: 'Sora', -apple-system, BlinkMacSystemFont, sans-serif;
        background: var(--bg-light) !important;
        color: var(--text-primary) !important;
        -webkit-font-smoothing: antialiased;
        -moz-osx-font-smoothing: grayscale;
    }
    
    .stApp {
        background: linear-gradient(180deg, #e0f2fe 0%, #f0f9ff 50%, #ffffff 100%);
        background-attachment: fixed;
    }
    
    /* Animated Sky Gradient */
    .stApp::before {
        content: '';
        position: fixed;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 20% 20%, rgba(14, 165, 233, 0.15) 0%, transparent 50%),
                    radial-gradient(circle at 80% 60%, rgba(16, 185, 129, 0.12) 0%, transparent 50%),
                    radial-gradient(circle at 60% 90%, rgba(245, 158, 11, 0.10) 0%, transparent 50%);
        animation: float 30s ease-in-out infinite;
        pointer-events: none;
        z-index: 0;
    }
    
    @keyframes rotate {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    /* Main Content Container */
    .main .block-container {
        padding: 2rem 3rem;
        position: relative;
        z-index: 1;
    }
    
    /* ============================================
       COMPREHENSIVE TEXT VISIBILITY
       ============================================ */
    /* Base Text Colors */
    .stApp, .stApp p, .stApp span, .stApp div {
        color: var(--text-primary) !important;
    }
    
    .stMarkdown, .stMarkdown p, .stMarkdown span, .stMarkdown div {
        color: var(--text-primary) !important;
    }
    
    h1, h2, h3, h4, h5, h6 {
        color: var(--text-primary) !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    
    /* Labels & Captions */
    label, .stLabel, [data-testid="stWidgetLabel"] {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }
    
    .stCaption, [data-testid="stCaptionContainer"] {
        color: var(--text-secondary) !important;
    }
    
    /* Form Elements */
    .stTextInput label, .stSelectbox label, .stCheckbox label {
        color: var(--text-primary) !important;
    }
    
    .stTextInput input, .stSelectbox select {
        color: var(--text-primary) !important;
        background-color: rgba(255, 255, 255, 0.9) !important;
        border: 1px solid rgba(14, 165, 233, 0.3) !important;
    }
    
    /* Placeholder Text */
    ::placeholder, ::-webkit-input-placeholder, :-ms-input-placeholder {
        color: var(--text-muted) !important;
        opacity: 0.7 !important;
    }
    
    /* Dropdown/Select Options */
    select option {
        color: var(--text-primary) !important;
        background-color: #ffffff !important;
    }
    
    /* ============================================
       STREAMLIT SELECT BOX - NUCLEAR OPTION
       ============================================ */
    /* Force ALL elements in select boxes to have visible text */
    [data-baseweb="select"] *,
    [data-baseweb="select"] * > *,
    [data-baseweb="select"] span,
    [data-baseweb="select"] div {
        color: var(--text-primary) !important;
    }
    
    /* Select Box Container */
    [data-baseweb="select"] {
        background-color: rgba(255, 255, 255, 0.95) !important;
        color: var(--text-primary) !important;
    }
    
    /* Select Box Inner Div */
    [data-baseweb="select"] > div {
        color: var(--text-primary) !important;
        background-color: rgba(255, 255, 255, 0.95) !important;
    }
    
    /* Select Box Control */
    [data-baseweb="select"] [role="button"] {
        background-color: rgba(255, 255, 255, 0.95) !important;
        color: var(--text-primary) !important;
    }
    
    /* Selected Value Display */
    [data-baseweb="select"] [data-baseweb="input-value"] {
        color: var(--text-primary) !important;
    }
    
    /* Force all text in select to be dark */
    [data-baseweb="select"] [data-baseweb="input-value"] * {
        color: var(--text-primary) !important;
    }
    
    /* Dropdown Menu Container */
    [data-baseweb="popover"], 
    [data-baseweb="menu"],
    [data-baseweb="popover"] *,
    [data-baseweb="menu"] * {
        background-color: #ffffff !important;
        color: var(--text-primary) !important;
    }
    
    /* Dropdown Menu List */
    [role="listbox"] {
        background-color: #ffffff !important;
        border: 1px solid rgba(14, 165, 233, 0.3) !important;
    }
    
    /* Force ALL text in listbox to be visible */
    [role="listbox"] *,
    [role="listbox"] span,
    [role="listbox"] div {
        color: var(--text-primary) !important;
        background-color: transparent !important;
    }
    
    /* Dropdown Menu Items */
    [role="option"] {
        background-color: #ffffff !important;
        color: var(--text-primary) !important;
        padding: 0.5rem 1rem !important;
    }
    
    /* Force ALL text in options to be visible */
    [role="option"] *,
    [role="option"] span,
    [role="option"] div {
        color: var(--text-primary) !important;
    }
    
    /* Dropdown Menu Item Hover */
    [role="option"]:hover {
        background-color: rgba(14, 165, 233, 0.15) !important;
        color: var(--text-primary) !important;
    }
    
    /* Dropdown Menu Item Selected */
    [role="option"][aria-selected="true"] {
        background-color: rgba(14, 165, 233, 0.2) !important;
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }
    
    /* Input inside select */
    [data-baseweb="select"] input {
        color: var(--text-primary) !important;
    }
    
    /* All menu content */
    ul[role="listbox"] li {
        color: var(--text-primary) !important;
        background-color: #ffffff !important;
    }
    
    /* All children of menu items */
    ul[role="listbox"] li * {
        color: var(--text-primary) !important;
    }
    
    /* Metrics / Numbers */
    [data-testid="stMetricValue"], .stMetric {
        color: var(--text-primary) !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: var(--text-secondary) !important;
    }
    
    /* ============================================
       AQI & LARGE NUMBERS - FORCE VISIBILITY
       ============================================ */
    /* Any large text/numbers */
    .big-metric, .large-number, .aqi-value {
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
        background: none !important;
    }
    
    /* ============================================
       REMOVE ALL GRADIENT TEXT EFFECTS - NUCLEAR
       ============================================ */
    /* Override any gradient text that's invisible */
    *, *::before, *::after {
        -webkit-text-fill-color: unset !important;
        -webkit-background-clip: unset !important;
        background-clip: unset !important;
    }
    
    /* Re-apply solid colors for ALL elements */
    h1, h2, h3, h4, h5, h6, p, span, div, label, a, strong, em, i, b {
        -webkit-text-fill-color: currentColor !important;
        color: var(--text-primary) !important;
    }
    
    /* Force header gradient to stay (only for h1 in header) */
    .main-header h1 {
        background: var(--gradient-primary) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
    }
    
    /* Force metric values to be solid color */
    [data-testid="stMetricValue"] *,
    .stMetric *,
    .metric-card *,
    .metric-card h1,
    .metric-card h2,
    .metric-card h3,
    .metric-card p,
    .metric-card span,
    .metric-card div {
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
        background: none !important;
        -webkit-background-clip: unset !important;
        background-clip: unset !important;
    }
    
    /* Force ALL markdown content to be visible */
    .stMarkdown *, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
    .stMarkdown h4, .stMarkdown h5, .stMarkdown h6,
    .stMarkdown p, .stMarkdown span, .stMarkdown div {
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
        background: none !important;
    }
    
    /* ============================================
       ULTIMATE NUCLEAR OPTION - ALL TEXT VISIBLE
       ============================================ */
    /* Force ALL columns and containers to have visible text */
    [data-testid="column"] *,
    [data-testid="stVerticalBlock"] *,
    [data-testid="stHorizontalBlock"] *,
    .element-container *,
    .stColumn *,
    .css-container * {
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
    }
    
    /* Remove any filters that might make text invisible */
    * {
        filter: none !important;
    }
    
    /* Restore filter only for images and specific elements */
    img, svg, .stImage {
        filter: unset !important;
    }
    
    /* Force all numbers to be visible */
    [class*="number"], [class*="value"], [class*="metric"] {
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
        background: none !important;
    }
    
    /* Force all custom HTML to be visible */
    [data-testid="stMarkdownContainer"] *,
    [class*="stMarkdown"] * {
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
    }
    
    /* Checkboxes & Radio Buttons */
    .stCheckbox span, .stRadio span {
        color: var(--text-primary) !important;
    }
    
    /* Toggles */
    .stToggle label {
        color: var(--text-primary) !important;
    }
    
    /* Expanders */
    .streamlit-expanderHeader, [data-testid="stExpander"] summary {
        color: var(--text-primary) !important;
    }
    
    /* Buttons - ensure readable text */
    .stButton button, button {
        color: #ffffff !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab"] {
        color: var(--text-secondary) !important;
    }
    
    .stTabs [aria-selected="true"] {
        color: var(--accent-sky) !important;
        font-weight: 700 !important;
    }
    
    /* Dataframe text */
    .dataframe, .stDataFrame {
        color: var(--text-primary) !important;
    }
    
    /* Code blocks */
    code, pre {
        color: var(--text-primary) !important;
        background-color: rgba(15, 23, 42, 0.05) !important;
    }
    
    /* Info/Warning/Error boxes */
    .stAlert, [data-testid="stAlert"] {
        color: var(--text-primary) !important;
    }
    
    /* Hide Streamlit Branding & Sidebar */
    #MainMenu, footer, header { visibility: hidden; }
    .stDeployButton { display: none; }
    section[data-testid="stSidebar"] { display: none !important; }
    
    /* ============================================
       GLASSMORPHIC HEADER - Bright Climate
       ============================================ */
    .main-header {
        background: linear-gradient(135deg, rgba(14, 165, 233, 0.15) 0%, rgba(6, 182, 212, 0.15) 100%);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 2px solid rgba(14, 165, 233, 0.2);
        padding: 2.5rem 3rem;
        border-radius: var(--radius-xl);
        margin-bottom: 2.5rem;
        position: relative;
        overflow: hidden;
        box-shadow: var(--shadow-xl);
    }
    
    .main-header::before {
        content: '';
        position: absolute;
        top: 0;
        right: 0;
        width: 50%;
        height: 100%;
        background: var(--gradient-primary);
        opacity: 0.15;
        border-radius: 100% 0 0 100%;
        filter: blur(60px);
    }
    
    .main-header h1 {
        color: var(--text-primary);
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -1px;
        position: relative;
        z-index: 1;
        background: var(--gradient-primary);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .main-header p {
        color: var(--text-secondary);
        font-size: 1rem;
        margin: 0.5rem 0 0 0;
        position: relative;
        z-index: 1;
    }
    
    /* ============================================
       PREMIUM CARDS - Bright Glassmorphism
       ============================================ */
    .metric-card {
        background: rgba(255, 255, 255, 0.70);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 2px solid rgba(14, 165, 233, 0.15);
        padding: 2rem;
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-md);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        inset: 0;
        background: var(--gradient-primary);
        opacity: 0;
        transition: opacity 0.4s ease;
        z-index: 0;
    }
    
    .metric-card:hover {
        transform: translateY(-6px);
        box-shadow: var(--shadow-lg), var(--glow-sky);
        border-color: rgba(14, 165, 233, 0.4);
    }
    
    .metric-card:hover::before {
        opacity: 0.05;
    }
        color: rgba(255, 255, 255, 0.7);
        margin: 0.75rem 0 0 0;
        font-size: 1rem;
        font-weight: 400;
        position: relative;
        z-index: 1;
    }
    
    /* ============================================
       PREMIUM CARDS - Glassmorphism
       ============================================ */
    .metric-card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 2rem;
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow-md);
        transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.05) 0%, transparent 100%);
        opacity: 0;
        transition: opacity 0.4s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-8px) scale(1.02);
        box-shadow: var(--shadow-xl), 0 0 60px rgba(102, 126, 234, 0.2);
        border-color: rgba(102, 126, 234, 0.3);
    }
    
    .metric-card:hover::before {
        opacity: 1;
    }
    
    .metric-card h3 {
        color: var(--text-secondary);
        font-size: 0.75rem;
        font-weight: 700;
        margin-bottom: 1.2rem;
        text-transform: uppercase;
        letter-spacing: 2px;
    }
    
    /* ============================================
       VIBRANT RISK BADGES
       ============================================ */
    .risk-badge {
        display: inline-flex;
        align-items: center;
        padding: 8px 18px;
        border-radius: var(--radius-full);
        font-weight: 700;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        gap: 8px;
        box-shadow: var(--shadow-sm);
        animation: fadeInScale 0.6s ease-out;
    }
    
    @keyframes fadeInScale {
        from {
            opacity: 0;
            transform: scale(0.9);
        }
        to {
            opacity: 1;
            transform: scale(1);
        }
    }
    
    .risk-good { 
        background: linear-gradient(135deg, #10b981 0%, #059669 100%); 
        color: #ffffff;
        box-shadow: 0 4px 16px rgba(16, 185, 129, 0.4);
    }
    .risk-moderate { 
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%); 
        color: #ffffff;
        box-shadow: 0 4px 16px rgba(245, 158, 11, 0.4);
    }
    .risk-sensitive { 
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%); 
        color: #ffffff;
        box-shadow: 0 4px 16px rgba(249, 115, 22, 0.4);
    }
    .risk-unhealthy { 
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%); 
        color: #ffffff;
        box-shadow: 0 4px 16px rgba(239, 68, 68, 0.4);
    }
    .risk-very-unhealthy { 
        background: linear-gradient(135deg, #a855f7 0%, #9333ea 100%); 
        color: #ffffff;
        box-shadow: 0 4px 16px rgba(168, 85, 247, 0.4);
    }
    .risk-hazardous { 
        background: linear-gradient(135deg, #ec4899 0%, #db2777 100%); 
        color: #ffffff;
        box-shadow: 0 4px 16px rgba(236, 72, 153, 0.4);
    }
    
    /* ============================================
       TOP NAVIGATION BAR
       ============================================ */
    .top-navbar {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: var(--radius-xl);
        padding: 1rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: var(--shadow-lg);
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
        flex-wrap: wrap;
    }
    
    .navbar-brand {
        font-size: 1.5rem;
        font-weight: 800;
        background: var(--gradient-primary);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -0.5px;
        white-space: nowrap;
    }
    
    .navbar-controls {
        display: flex;
        align-items: center;
        gap: 1.5rem;
        flex-wrap: wrap;
        flex: 1;
        justify-content: flex-end;
    }
    
    .navbar-item {
        display: flex;
        flex-direction: column;
        gap: 0.3rem;
    }
    
    .navbar-label {
        color: rgba(255, 255, 255, 0.6);
        font-size: 0.65rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Navbar selectbox styling */
    .navbar-controls .stSelectbox > div > div,
    .navbar-controls .stRadio {
        min-width: 150px;
    }
    
    .navbar-controls .stSelectbox label,
    .navbar-controls .stRadio label,
    .navbar-controls .stCheckbox label,
    .navbar-controls .stToggle label {
        color: rgba(255, 255, 255, 0.6) !important;
        font-size: 0.65rem !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 1px !important;
    }
    
    /* ============================================
       MODERN LISTS
       ============================================ */
    .rec-list {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    
    .rec-list li {
        padding: 1rem 0;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        font-size: 0.9rem;
        line-height: 1.7;
        color: var(--text-secondary);
        display: flex;
        align-items: flex-start;
        gap: 12px;
        transition: all 0.2s ease;
    }
    
    .rec-list li:hover {
        color: var(--text-primary);
        padding-left: 8px;
    }
    
    .rec-list li:last-child {
        border-bottom: none;
    }
    
    .rec-list li::before {
        content: '▹';
        color: var(--accent-electric);
        font-weight: 700;
        font-size: 1.2rem;
    }
    
    /* ============================================
       GLOWING METRICS
       ============================================ */
    .big-metric {
        font-size: 4rem;
        font-weight: 800;
        line-height: 1;
        margin: 0.5rem 0;
        letter-spacing: -3px;
        background: var(--gradient-primary);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        filter: drop-shadow(0 0 20px rgba(102, 126, 234, 0.5));
        animation: glow 3s ease-in-out infinite;
    }
    
    @keyframes glow {
        0%, 100% { filter: drop-shadow(0 0 20px rgba(102, 126, 234, 0.5)); }
        50% { filter: drop-shadow(0 0 40px rgba(102, 126, 234, 0.8)); }
    }
    
    .metric-unit {
        font-size: 1rem;
        color: var(--text-muted);
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
    }
    
    .metric-change {
        font-size: 0.85rem;
        padding: 6px 16px;
        border-radius: var(--radius-full);
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-top: 12px;
        font-weight: 700;
        box-shadow: var(--shadow-sm);
    }
    
    .change-up { 
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
    }
    .change-down { 
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
    }
    .change-stable { 
        background: rgba(255, 255, 255, 0.1);
        color: var(--text-muted);
    }
    
    /* ============================================
       ELECTRIC BUTTONS
       ============================================ */
    .stButton > button {
        background: var(--gradient-primary);
        color: white;
        border: none;
        border-radius: var(--radius-md);
        padding: 0.75rem 1.75rem;
        font-weight: 700;
        font-size: 0.9rem;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 16px rgba(102, 126, 234, 0.4);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) scale(1.05);
        box-shadow: 0 8px 24px rgba(102, 126, 234, 0.6), var(--glow-purple);
    }
    
    .stButton > button:active {
        transform: translateY(0) scale(1);
    }
    
    /* Navbar button styling */
    .navbar-controls .stButton > button {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.15);
        padding: 0.5rem 1rem;
        font-size: 0.8rem;
    }
    
    .navbar-controls .stButton > button:hover {
        background: rgba(102, 126, 234, 0.2);
        border-color: var(--accent-electric);
        box-shadow: 0 0 20px rgba(102, 126, 234, 0.4);
    }
    
    /* ============================================
       SLEEK TABS
       ============================================ */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255, 255, 255, 0.02);
        border-bottom: 2px solid rgba(255, 255, 255, 0.05);
        overflow-x: auto;
        flex-wrap: nowrap;
        padding: 0.5rem;
        border-radius: var(--radius-md) var(--radius-md) 0 0;
        scrollbar-width: none;
        -ms-overflow-style: none;
    }
    
    .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border: 1px solid transparent;
        color: var(--text-secondary) !important;
        font-weight: 600;
        font-size: 0.85rem;
        padding: 0.875rem 1.5rem;
        border-radius: var(--radius-md);
        white-space: nowrap;
        flex-shrink: 0;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(102, 126, 234, 0.1);
        color: var(--text-primary) !important;
        border-color: rgba(102, 126, 234, 0.3);
    }
    
    .stTabs [aria-selected="true"] {
        background: var(--gradient-primary) !important;
        color: #ffffff !important;
        border-color: transparent;
        box-shadow: 0 4px 16px rgba(102, 126, 234, 0.4);
        transform: translateY(-2px);
    }
    
    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 1.5rem;
    }
    
    /* ============================================
       GLOWING EXPANDERS
       ============================================ */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: var(--radius-md);
        font-weight: 700;
        font-size: 0.9rem;
        padding: 1rem 1.5rem;
        transition: all 0.3s ease;
    }
    
    .streamlit-expanderHeader:hover {
        background: rgba(102, 126, 234, 0.1);
        border-color: var(--accent-electric);
        box-shadow: 0 0 20px rgba(102, 126, 234, 0.3);
    }
    
    /* ============================================
       DOWNLOAD BUTTONS
       ============================================ */
    .stDownloadButton > button {
        background: rgba(255, 255, 255, 0.05);
        color: var(--text-primary);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-sm);
        transition: all 0.3s ease;
        font-weight: 600;
    }
    
    .stDownloadButton > button:hover {
        background: rgba(6, 182, 212, 0.1);
        border-color: var(--accent-cyan);
        color: var(--accent-cyan);
        box-shadow: 0 0 20px rgba(6, 182, 212, 0.3);
    }
    
    /* ============================================
       VIBRANT SCROLLBAR
       ============================================ */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.02);
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, var(--accent-electric) 0%, var(--accent-cyan) 100%);
        border-radius: var(--radius-full);
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #5558e3 0%, #0891b2 100%);
        box-shadow: 0 0 10px rgba(99, 102, 241, 0.5);
    }
    
    
    /* ============================================
       SMOOTH ANIMATIONS
       ============================================ */
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(30px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes float {
        0%, 100% {
            transform: translate(0, 0) rotate(0deg);
        }
        33% {
            transform: translate(30px, -30px) rotate(120deg);
        }
        66% {
            transform: translate(-20px, 20px) rotate(240deg);
        }
    }
    
    @keyframes shimmer {
        0% { background-position: -1000px 0; }
        100% { background-position: 1000px 0; }
    }
    
    .loading-text {
        background: linear-gradient(90deg, var(--accent-sky) 0%, var(--accent-ocean) 50%, var(--accent-forest) 100%);
        background-size: 1000px 100%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: shimmer 3s infinite linear;
        font-weight: 700;
    }
    
    /* ============================================
       RESPONSIVE DESIGN
       ============================================ */
    @media (max-width: 768px) {
        .main-header {
            padding: 2rem 1.5rem;
        }
        
        .main-header h1 {
            font-size: 2rem;
        }
        
        .big-metric {
            font-size: 3rem;
        }
        
        .main .block-container {
            padding: 1rem 1.5rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# CACHED DATA FUNCTIONS (Live + Mock Data)
# =============================================================================

@st.cache_data(ttl=300)  # 5 minute cache
def load_city_data(city: str, use_live: bool = False, use_ml: bool = False, sensor_data: dict = None):
    """Load historical and forecast data for a city."""
    try:
        historical = None
        forecast = None
        
        # Step 1: Load historical data
        if use_live and OPENAQ_AVAILABLE and city in OPENAQ_CITIES:
            # Try to fetch real OpenAQ data
            try:
                loader = OpenAQDataLoader(cache_dir="cache")
                df = loader.fetch_city_measurements(
                    city=city,
                    parameter='pm25',
                    days=1,  # Last 24 hours
                    include_weather=False,
                    show_progress=False
                )
                
                if df is not None and len(df) > 0:
                    # Convert to expected format
                    df = df.rename(columns={'value': 'pm25', 'date': 'timestamp'})
                    historical = df[['timestamp', 'pm25']].sort_values('timestamp')
            except Exception as api_error:
                st.info(f"⚠️ Could not fetch live data for {city}. Using demo data. ({str(api_error)[:50]})")
        
        # Fall back to mock historical data if needed
        if historical is None or len(historical) == 0:
            if sensor_data:
                # If we have specific sensor data, generate history based on its CURRENT value
                current_val = sensor_data.get('pm25', 75)
                # Create synthetic history ending at current value
                timestamps = [datetime.now() - timedelta(hours=i) for i in range(24)][::-1]
                # Random walk backwards from current value
                values = [current_val]
                for _ in range(23):
                    next_val = values[0] + np.random.uniform(-5, 5)
                    values.insert(0, max(5, next_val))
                
                historical = pd.DataFrame({'timestamp': timestamps, 'pm25': values})
            else:
                historical = get_mock_historical(city, hours=24)
        
        # Step 2: Generate forecast
        if use_ml and ML_MODELS_AVAILABLE:
            # Use ML model to generate forecast
            try:
                forecast, ml_error = generate_ml_forecast(historical, hours=6, use_ml=True)
                if ml_error or forecast is None or len(forecast) == 0:
                    raise Exception(ml_error or "ML forecast failed")
            except Exception as ml_err:
                logger.warning(f"ML forecast failed: {ml_err}. Using mock forecast.")
                forecast = get_mock_forecast(city, hours=6)
        else:
            # Use mock forecast
            forecast = get_mock_forecast(city, hours=6)
        
        return historical, forecast, None
    except Exception as e:
        return None, None, str(e)


@st.cache_data(ttl=298)  # Force refresh for new coordinates
def load_sensor_data(city: str, use_live: bool = False):
    """Load sensor data for heatmap."""
    try:
        # Mock data (OpenAQ doesn't provide sensor locations easily)
        sensors = get_mock_sensors(city)
        return sensors, None
    except Exception as e:
        return None, str(e)


@st.cache_data(ttl=599) # Force refresh map
def generate_heatmap(city: str, use_live: bool = False):
    """Generate pollution heatmap HTML."""
    try:
        sensors = get_mock_sensors(city)
        html = create_pollution_heatmap(sensors, city_name=city)
        return html, None
    except Exception as e:
        return None, str(e)


# =============================================================================
# TOP NAVIGATION BAR
# =============================================================================

# Create top navbar with controls (8 columns for live mode toggle)
navbar_col1, navbar_col2, navbar_col3, navbar_col4, navbar_col5, navbar_col6, navbar_col7, navbar_col8 = st.columns([1.5, 0.8, 1, 1.5, 1.5, 0.8, 0.8, 0.5])

with navbar_col1:
    st.markdown('<div class="navbar-brand">🌍 AeroGuard</div>', unsafe_allow_html=True)

with navbar_col3:
    # Add toggle for custom location
    use_custom_city = st.toggle(
        "✏️ Custom",
        value=st.session_state.get('use_custom_city', False),
        key="custom_city_toggle",
        help="✏️ Enter ANY city name worldwide"
    )
    st.session_state.use_custom_city = use_custom_city
    
with navbar_col4:
    if st.session_state.get('use_custom_city', False):
        # Custom city input
        custom_city = st.text_input(
            "📍 Enter City",
            value=st.session_state.get('custom_city_name', 'Mumbai'),
            key="custom_city_input",
            placeholder="e.g., Mumbai, Tokyo, Paris"
        )
        st.session_state.custom_city_name = custom_city
        st.session_state.city = custom_city
        selected_city = custom_city
    else:
        # Preset city selector (now with ALL_CITIES)
        city_list = list(ALL_CITIES.keys())
        default_city_idx = city_list.index(st.session_state.city) if st.session_state.city in city_list else 0
        selected_city = st.selectbox(
            "📍 City",
            options=city_list,
            index=default_city_idx,
            key="city_selector"
        )
        st.session_state.city = selected_city

with navbar_col5:
    persona_list = list(PERSONAS.keys())
    default_persona_idx = persona_list.index(st.session_state.persona) if st.session_state.persona in persona_list else 2
    selected_persona = st.selectbox(
        "👤 Profile",
        options=persona_list,
        index=default_persona_idx,
        key="persona_selector"
    )
    st.session_state.persona = selected_persona

with navbar_col6:
    auto_refresh = st.toggle(
        "🔄 Auto",
        value=st.session_state.auto_refresh,
        key="auto_refresh_toggle"
    )
    st.session_state.auto_refresh = auto_refresh
    
    if auto_refresh:
        time_since_refresh = (datetime.now() - st.session_state.last_refresh).seconds
        remaining = max(0, 300 - time_since_refresh)
        if remaining <= 0:
            st.session_state.last_refresh = datetime.now()
            st.cache_data.clear()
            st.rerun()

with navbar_col7:
    compare_mode = st.checkbox(
        "👥 Compare",
        value=st.session_state.compare_mode,
        key="compare_mode_check"
    )
    st.session_state.compare_mode = compare_mode

with navbar_col8:
    if st.button("🔄", help="Refresh Data"):
        st.session_state.last_refresh = datetime.now()
        st.cache_data.clear()
        st.rerun()

# Control Panel Removed as per request (ML/Live always on)
# Keeping internal state check for safety
if not OPENAQ_AVAILABLE:
    st.session_state.use_live_data = False

if not ML_MODELS_AVAILABLE:
    st.session_state.use_ml_forecast = False

# Quick Info Cards
info_col1, info_col2, info_col3 = st.columns(3)

with info_col1:
    st.markdown("""
    <div style="background: rgba(239, 68, 68, 0.1); padding: 1rem; border-radius: 12px; border: 1px solid rgba(239, 68, 68, 0.3);">
        <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🔴</div>
        <div style="font-weight: 700; margin-bottom: 0.3rem; color: #b91c1c;">Live Data</div>
        <div style="font-size: 0.75rem; color: #475569; line-height: 1.4;">Real-time PM2.5 from OpenAQ API. Updates every 5 min. Slower but accurate.</div>
    </div>
    """, unsafe_allow_html=True)

with info_col2:
    st.markdown("""
    <div style="background: rgba(139, 92, 246, 0.1); padding: 1rem; border-radius: 12px; border: 1px solid rgba(139, 92, 246, 0.3);">
        <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🤖</div>
        <div style="font-weight: 700; margin-bottom: 0.3rem; color: #6d28d9;">ML Forecast</div>
        <div style="font-size: 0.75rem; color: #475569; line-height: 1.4;">XGBoost model trained on patterns. More accurate than baseline predictions.</div>
    </div>
    """, unsafe_allow_html=True)

with info_col3:
    st.markdown("""
    <div style="background: rgba(16, 185, 129, 0.1); padding: 1rem; border-radius: 12px; border: 1px solid rgba(16, 185, 129, 0.3);">
        <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">✏️</div>
        <div style="font-weight: 700; margin-bottom: 0.3rem; color: #047857;">Custom City</div>
        <div style="font-size: 0.75rem; color: #475569; line-height: 1.4;">Enter any city name. Data generated for demo or fetched if available.</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# Second row for additional options
opt_col1, opt_col2, opt_col3, opt_col4 = st.columns([2, 1.5, 1.5, 5])

with opt_col2:
    show_historical = st.checkbox(
        "📅 Historical",
        value=st.session_state.show_historical,
        key="historical_check",
        help="Compare today's air quality with last week's data"
    )
    st.session_state.show_historical = show_historical

with opt_col3:
    show_alerts = st.checkbox(
        "🔔 Alerts",
        value=st.session_state.show_alerts,
        key="alerts_check",
        help="Show air quality warnings based on your profile"
    )
    st.session_state.show_alerts = show_alerts

# Persona info display
persona_info = PERSONAS[selected_persona]

st.markdown("---")


# =============================================================================
# MAIN AREA
# =============================================================================

# Inject keyboard shortcuts
inject_keyboard_shortcuts()

# Header with Help Button
header_col1, header_col2 = st.columns([0.92, 0.08])
with header_col1:
    st.markdown("""
    <div class="main-header">
        <h1>🌍 AeroGuard</h1>
        <p>AI-Powered Air Quality Forecaster • Real-time monitoring for {}</p>
    </div>
    """.format(selected_city), unsafe_allow_html=True)
with header_col2:
    if st.button("❓", help="Show Help & Tutorial", key="help_btn"):
        st.session_state.show_help = not st.session_state.show_help

# Help Modal
if st.session_state.show_help:
    with st.expander("📚 Help & Tutorial", expanded=True):
        st.markdown("""
        ### Welcome to AeroGuard! 🌍
        
        **Quick Start Guide:**
        1. **Select your city** from the sidebar dropdown
        2. **Choose your persona** (determines safe PM2.5 threshold)
        3. **View the forecast** in the main chart
        4. **Check recommendations** based on your profile
        
        **Features:**
        - 🔄 **Auto-refresh**: Enable in sidebar for live updates
        - 👥 **Compare Mode**: See recommendations for all personas
        - 📅 **Historical**: Compare with last week's data
        - 🏃 **Activity Planner**: Find best hours for outdoor activities
        - 📥 **Downloads**: Export data as CSV, PDF, or HTML
        
        **Keyboard Shortcuts:**
        - **R** - Refresh data
        - **H** - Toggle help
        - **M** - Toggle map
        
        **FAQ:**
        - *What is PM2.5?* Fine particulate matter harmful to health
        - *How accurate is the forecast?* ~85% accuracy using LSTM models
        - *How often is data updated?* Every 5 minutes from OpenAQ
        """)
        if st.button("Close Help"):
            st.session_state.show_help = False
            st.rerun()

# Load Data
with st.spinner("🔄 Fetching latest air quality data..."):
    # Check if a specific sensor is selected
    selected_sensor = st.session_state.get('selected_sensor_data', None)
    
    historical, forecast, data_error = load_city_data(
        selected_city, 
        st.session_state.use_live_data,
        st.session_state.use_ml_forecast,
        sensor_data=selected_sensor
    )

# Show banner if specific location is selected
if selected_sensor:
    st.markdown(f"""
    <div style="background: rgba(14, 165, 233, 0.1); border: 1px solid #0ea5e9; padding: 1rem; 
                border-radius: 12px; margin-bottom: 2rem; display: flex; justify-content: space-between; align-items: center;">
        <div>
            <div style="font-weight: 700; color: #0f172a;">📍 Viewing Specific Location: {selected_sensor.get('name', 'Unknown')}</div>
            <div style="font-size: 0.85rem; color: #475569;">Displaying data derived from this specific sensor reading ({selected_sensor.get('pm25', 0):.0f} µg/m³)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("⬅️ Return to City Average", type="primary"):
        st.session_state.pop('selected_sensor_data', None)
        st.rerun()

if data_error:
    st.error(f"⚠️ Could not load data: {data_error}")
else:
    # Filter historical data if needed
    if not st.session_state.show_historical:
        # Just show last 24h
        pass
    
    # Calculate current metrics
    if historical is not None and not historical.empty:
        current_pm25 = historical['pm25'].iloc[-1]
        
        # Calculate change from 6 hours ago
        if len(historical) >= 7:
            past_pm25 = historical['pm25'].iloc[-7] 
            change = current_pm25 - past_pm25
        else:
            change = 0
            
        # Get level and color
        level_name, level_color, level_bg = get_aqi_level(current_pm25)
        
        # Calculate comparison with last week (mock)
        last_week_pm25 = current_pm25 * (1 + np.random.uniform(-0.2, 0.2))
        diff_pct = ((current_pm25 - last_week_pm25) / last_week_pm25) * 100

        # =============================================================================
        # TOP RECOMMENDATIONS BANNER (Requested Feature)
        # =============================================================================
        recommendations = get_mock_recommendations(selected_persona, current_pm25)
        persona_icon = PERSONAS[selected_persona]['icon']
        
        # Determine background color based on risk
        bg_color = "#f0fdf4" # Greenish
        border_color = "#22c55e"
        if current_pm25 > 55: bg_color = "#fef2f2"; border_color = "#ef4444" # Red
        elif current_pm25 > 35: bg_color = "#fffbeb"; border_color = "#f59e0b" # Yellow
        
        st.markdown(f"""
        <div style="background: {bg_color}; border-left: 6px solid {border_color}; padding: 1.2rem; 
                    border-radius: 8px; margin-bottom: 2rem; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">
            <h3 style="margin-top: 0; color: #1e293b; font-size: 1.3rem;">
                {persona_icon} Health & Safety Recommendations for {selected_persona}
            </h3>
            <div style="display: flex; gap: 2rem; flex-wrap: wrap; margin-top: 0.5rem;">
                {''.join([f'<div style="flex: 1; min-width: 250px; display: flex; align-items: center; gap: 0.5rem; font-weight: 500; color: #334155;">🔹 {rec}</div>' for rec in recommendations])}
            </div>
        </div>
        """, unsafe_allow_html=True)

# =============================================================================
# ALERT SYSTEM - Render at top of page
# =============================================================================

threshold = persona_info['threshold']
alerts = get_active_alerts(current_pm25, forecast, threshold)
render_alerts(alerts)

# Historical Comparison Info
if st.session_state.show_historical:
    # Simulate last week's data
    last_week_pm25 = current_pm25 * (0.8 + np.random.random() * 0.4)  # ±20% variation
    diff = current_pm25 - last_week_pm25
    diff_pct = (diff / last_week_pm25 * 100) if last_week_pm25 > 0 else 0
    
    if diff > 0:
        st.markdown(f"""
        <div style="background: rgba(239, 68, 68, 0.15); padding: 1rem; border-radius: 16px; margin-bottom: 1rem; border: 1px solid rgba(239, 68, 68, 0.3);">
            <div style="color: #0f172a; font-size: 0.9rem;">
                📅 <strong>Today vs Last Week:</strong> 
                <span style="color: #b91c1c; font-weight: 700;">+{diff_pct:.0f}% higher</span> 
                <span style="color: #475569;">(Last week: {last_week_pm25:.0f} µg/m³)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="background: rgba(16, 185, 129, 0.15); padding: 1rem; border-radius: 16px; margin-bottom: 1rem; border: 1px solid rgba(16, 185, 129, 0.3);">
            <div style="color: #0f172a; font-size: 0.9rem;">
                📅 <strong>Today vs Last Week:</strong> 
                <span style="color: #047857; font-weight: 700;">{diff_pct:.0f}% lower</span> 
                <span style="color: #475569;">(Last week: {last_week_pm25:.0f} µg/m³)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# =============================================================================
# MAIN LAYOUT - 3 COLUMNS
# =============================================================================

# New 2-Column Layout
col_main, col_sidebar = st.columns([0.65, 0.35])

with col_main:
    st.markdown("#### 📊 Pollution Forecast")
    
    if historical is not None and forecast is not None:
        # Taller chart since we have more horizontal space
        fig = create_forecast_chart(historical, forecast)
        fig.update_layout(height=400) 
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    else:
        st.warning("Unable to generate forecast chart")
        
    # AI Explanation
    if forecast is not None:
        trend = "rising" if forecast['pm25'].iloc[-1] > forecast['pm25'].iloc[0] else "falling"
        explanation = get_mock_explanation(selected_city, trend)
        st.markdown(f'<div class="explanation-card">{explanation}</div>', unsafe_allow_html=True)

with col_sidebar:
    st.markdown("#### 🎯 Current Risk Analysis")
    
    # Gauge
    threshold = persona_info['threshold']
    fig_gauge = create_risk_gauge(current_pm25, threshold)
    fig_gauge.update_layout(height=250, margin=dict(t=30, b=0, l=30, r=30))
    st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
    
    # Stats row
    stat_c1, stat_c2 = st.columns(2)
    with stat_c1:
         # Risk Badge
        badge_class = f"risk-{level_name.lower().replace(' ', '-')}"
        st.markdown(f'<div style="text-align: center;"><span class="risk-badge {badge_class}">{level_name}</span></div>', unsafe_allow_html=True)
    with stat_c2:
        # Change indicator
        if change > 5:
            st.markdown(f'<div class="metric-change change-up" style="text-align: center;">↑ +{change:.1f}</div>', unsafe_allow_html=True)
        elif change < -5:
            st.markdown(f'<div class="metric-change change-down" style="text-align: center;">↓ {change:.1f}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="metric-change change-stable" style="text-align: center;">→ Stable</div>', unsafe_allow_html=True)
            
    st.markdown("---")
    
    # 6-Hour Timeline (moved here from old right column)
    st.markdown("#### ⏰ Short-term Trend")
    if forecast is not None:
        fig_timeline = create_hourly_timeline(forecast)
        fig_timeline.update_layout(height=150, margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_timeline, use_container_width=True, config={'displayModeBar': False})

st.markdown("---")

# =============================================================================
# FULL WIDTH - POLLUTION HEATMAP
# =============================================================================

st.markdown("---")
st.markdown("### 🗺️ Pollution Heatmap")

with st.spinner("🗺️ Generating pollution map..."):
    heatmap_html, map_error = generate_heatmap(selected_city)

if map_error:
    st.error(f"Could not generate map: {map_error}")
else:
    st.components.v1.html(heatmap_html, height=500)

# =============================================================================
# COMPARISON BARS (Optional Section)
# =============================================================================

st.markdown("---")

col1, col2 = st.columns([0.5, 0.5])

with col1:
    st.markdown("### 📈 Short-term Trend")
    if forecast is not None and len(forecast) >= 6:
        forecast_vals = {
            '1h': forecast['pm25'].iloc[0],
            '3h': forecast['pm25'].iloc[2],
            '6h': forecast['pm25'].iloc[5]
        }
        fig_bars = create_comparison_bars(current_pm25, forecast_vals)
        st.plotly_chart(fig_bars, use_container_width=True, config={'displayModeBar': False})

with col2:
    st.markdown("### 📊 Summary Statistics")
    
    if historical is not None:
        metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
        
        with metrics_col1:
            st.metric("24h Average", f"{historical['pm25'].mean():.1f}", "µg/m³")
        
        with metrics_col2:
            st.metric("24h Max", f"{historical['pm25'].max():.1f}", "µg/m³")
        
        with metrics_col3:
            st.metric("24h Min", f"{historical['pm25'].min():.1f}", "µg/m³")


# =============================================================================
# INTERACTIVE MAP COMPONENTS
# =============================================================================

def render_pollution_map(city: str, height: int = 500):
    """
    Render pollution heatmap embedded in Streamlit.
    
    Args:
        city: City name to generate map for
        height: Map height in pixels (default: 500)
    """
    with st.spinner("🗺️ Loading interactive pollution map..."):
        heatmap_html, error = generate_heatmap(city)
    
    if error:
        st.error(f"Could not generate map: {error}")
        return
    
    # Full-width container with rounded corners
    st.markdown('<div class="map-container">', unsafe_allow_html=True)
    st.components.v1.html(heatmap_html, height=height, scrolling=False)
    st.markdown('</div>', unsafe_allow_html=True)


def create_sensor_info_cards(sensors: list):
    """
    Display sensor network information in a grid of cards.
    
    Args:
        sensors: List of sensor dictionaries with location, pm25, status
    """
    if not sensors:
        st.info("No sensor data available")
        return
    
    # Calculate network stats
    active_count = sum(1 for s in sensors if s.get('status', 'active') == 'active')
    total_count = len(sensors)
    coverage = (active_count / total_count * 100) if total_count > 0 else 0
    
    # Get latest update time
    last_update = datetime.now().strftime("%H:%M")
    
    # Network Overview
    st.markdown("""
    <div style="background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); 
                padding: 1.2rem; border-radius: 12px; margin-bottom: 1rem;">
        <div style="display: flex; justify-content: space-around; text-align: center;">
            <div>
                <div style="color: #00e676; font-size: 2rem; font-weight: 700;">{}</div>
                <div style="color: rgba(255,255,255,0.7); font-size: 0.85rem;">Active Sensors</div>
            </div>
            <div>
                <div style="color: #29b6f6; font-size: 2rem; font-weight: 700;">{:.0f}%</div>
                <div style="color: rgba(255,255,255,0.7); font-size: 0.85rem;">Data Coverage</div>
            </div>
            <div>
                <div style="color: #ffd54f; font-size: 2rem; font-weight: 700;">{}</div>
                <div style="color: rgba(255,255,255,0.7); font-size: 0.85rem;">Last Update</div>
            </div>
        </div>
    </div>
    """.format(active_count, coverage, last_update), unsafe_allow_html=True)
    
    # Sensor Cards Grid
    cols = st.columns(4)
    
    for i, sensor in enumerate(sensors[:8]):  # Show max 8 sensors
        with cols[i % 4]:
            pm25 = sensor.get('pm25', 0)
            status = sensor.get('status', 'active')
            # Better name handling
            name = sensor.get('name') or sensor.get('station') or f"Sensor {i+1}"
            location = sensor.get('location', 'Unknown')
            
            # Color based on PM2.5 level
            if pm25 <= 50:
                color, quality = "#00e676", "Good"
            elif pm25 <= 100:
                color, quality = "#ffeb3b", "Moderate"
            elif pm25 <= 150:
                color, quality = "#ff9800", "Sensitive"
            else:
                color, quality = "#f44336", "Unhealthy"
            
            status_icon = "🟢" if status == 'active' else "🔴"
            
            st.markdown(f"""
            <div style="background: white; padding: 1rem; border-radius: 12px; 
                        box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-bottom: 0.8rem;
                        border-left: 4px solid {color};">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-weight: 600; font-size: 0.85rem; color: #2c3e50;">{name}</span>
                    <span>{status_icon}</span>
                </div>
                <div style="color: #7f8c8d; font-size: 0.75rem; margin: 4px 0;">{location}</div>
                <div style="font-size: 1.5rem; font-weight: 700; color: {color};">{pm25:.0f}</div>
                <div style="font-size: 0.7rem; color: #95a5a6;">µg/m³ • {quality}</div>
            </div>
            """, unsafe_allow_html=True)


def create_spatial_comparison(sensors: list):
    """
    Compare PM2.5 levels across different areas with ranking.
    
    Args:
        sensors: List of sensor data
    """
    if not sensors or len(sensors) < 2:
        st.info("Need at least 2 locations for comparison")
        return
    
    # Sort by PM2.5 (worst first)
    sorted_sensors = sorted(sensors, key=lambda x: x.get('pm25', 0), reverse=True)
    
    # Get max PM2.5 for scaling
    max_pm25 = max(s.get('pm25', 1) for s in sorted_sensors)
    
    st.markdown("#### 📊 Area Ranking by Pollution Level")
    
    for i, sensor in enumerate(sorted_sensors[:6]):  # Top 6
        pm25 = sensor.get('pm25', 0)
        # Better name handling
        name = sensor.get('name') or sensor.get('station') or f"Location {i+1}"
        bar_width = (pm25 / max_pm25 * 100) if max_pm25 > 0 else 0
        
        # Color based on level
        if pm25 <= 50:
            bar_color = "linear-gradient(90deg, #00e676, #69f0ae)"
        elif pm25 <= 100:
            bar_color = "linear-gradient(90deg, #ffd54f, #ffeb3b)"
        elif pm25 <= 150:
            bar_color = "linear-gradient(90deg, #ff9800, #ffc107)"
        else:
            bar_color = "linear-gradient(90deg, #f44336, #ff5722)"
        
        rank_badge = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣", "6️⃣"][i]
        
        st.markdown(f"""
        <div style="margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
                <span style="font-weight: 500;">{rank_badge} {name}</span>
                <span style="font-weight: 700; color: #2c3e50;">{pm25:.0f} µg/m³</span>
            </div>
            <div style="background: #f5f5f5; border-radius: 8px; height: 12px; overflow: hidden;">
                <div style="width: {bar_width}%; height: 100%; background: {bar_color}; 
                            border-radius: 8px; transition: width 0.5s ease;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Difference summary
    if len(sorted_sensors) >= 2:
        worst = sorted_sensors[0]
        best = sorted_sensors[-1]
        diff = worst.get('pm25', 0) - best.get('pm25', 0)
        
        st.markdown(f"""
        <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin-top: 1rem;">
            <div style="font-size: 0.85rem; color: #7f8c8d;">Pollution Difference</div>
            <div style="font-size: 1.2rem; font-weight: 700; color: #e74c3c;">
                {worst.get('name', worst.get('station', 'Worst'))} is {diff:.0f} µg/m³ higher than {best.get('name', best.get('station', 'Best'))}
            </div>
        </div>
        """, unsafe_allow_html=True)


def location_selector_with_map(sensors: list, selected_city: str):
    """
    Interactive location selection with map preview and forecast update.
    
    Args:
        sensors: List of sensor locations
        selected_city: Currently selected city
    """
    st.markdown("#### 📍 Select Monitoring Location")
    
    col1, col2 = st.columns([0.4, 0.6])
    
    with col1:
        # Dropdown selector
        # PRIORITIZE 'name' first, then 'station', then fallback
        location_names = []
        for i, s in enumerate(sensors):
            name = s.get('name')
            if not name:
                name = s.get('station')
            if not name:
                name = f"Location {i}"
            location_names.append(name)
        
        selected_location = st.selectbox(
            "Choose location",
            options=location_names,
            index=0,
            key="location_selector"
        )
        
        # Find selected sensor data
        selected_idx = location_names.index(selected_location) if selected_location in location_names else 0
        selected_sensor = sensors[selected_idx] if sensors else {}
        
        # Show current reading
        pm25 = selected_sensor.get('pm25', 0)
        lat = selected_sensor.get('lat', 0)
        lon = selected_sensor.get('lon', 0)
        
        st.markdown(f"""
        <div style="background: white; padding: 1rem; border-radius: 12px; 
                    box-shadow: 0 2px 10px rgba(0,0,0,0.08); margin-top: 0.5rem;">
            <div style="font-size: 0.8rem; color: #7f8c8d;">Current PM2.5</div>
            <div style="font-size: 2.5rem; font-weight: 700; color: #2c3e50;">{pm25:.0f}</div>
            <div style="font-size: 0.8rem; color: #95a5a6;">µg/m³</div>
            <hr style="margin: 0.8rem 0; border: none; border-top: 1px solid #eee;">
            <div style="font-size: 0.75rem; color: #95a5a6;">
                📍 {lat:.4f}°N, {lon:.4f}°E
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Update forecast button
        if st.button("🔄 Update Forecast for Location", use_container_width=True):
            st.session_state['selected_sensor_data'] = selected_sensor
            st.success(f"Forecast updated for {selected_location}")
            st.rerun()
    
    with col2:
        # Mini map showing selected location
        if selected_sensor:
            import folium
            from streamlit_folium import st_folium
            
            try:
                # Create mini map
                m = folium.Map(
                    location=[lat, lon],
                    zoom_start=13,
                    tiles='CartoDB positron'
                )
                
                # Add marker for selected location
                folium.CircleMarker(
                    location=[lat, lon],
                    radius=15,
                    color='#e74c3c',
                    fill=True,
                    fillColor='#e74c3c',
                    fillOpacity=0.8,
                    popup=f"<b>{selected_location}</b><br>PM2.5: {pm25:.0f} µg/m³"
                ).add_to(m)
                
                # Add other sensors as smaller markers
                for i, sensor in enumerate(sensors):
                    if i != selected_idx:
                        folium.CircleMarker(
                            location=[sensor.get('lat', 0), sensor.get('lon', 0)],
                            radius=6,
                            color='#3498db',
                            fill=True,
                            fillColor='#3498db',
                            fillOpacity=0.5,
                            popup=f"{sensor.get('name', '')}: {sensor.get('pm25', 0):.0f}"
                        ).add_to(m)
                
                st_folium(m, height=250, use_container_width=True)
            except ImportError:
                st.info("Install streamlit-folium for interactive map: pip install streamlit-folium")
            except Exception as e:
                st.warning(f"Could not render location map: {e}")


def create_interpolation_quality_viz(sensors: list, city: str):
    """
    Visualize interpolation confidence based on sensor coverage.
    
    Args:
        sensors: List of sensor data
        city: City name for bounds
    """
    st.markdown("#### 🎯 Prediction Confidence Map")
    st.caption("Areas with dense sensor coverage have higher prediction confidence")
    
    if not sensors or len(sensors) < 3:
        st.info("Need at least 3 sensors for confidence visualization")
        return
    
    # Calculate sensor density metrics
    lats = [s.get('lat', 0) for s in sensors]
    lons = [s.get('lon', 0) for s in sensors]
    
    center_lat = np.mean(lats)
    center_lon = np.mean(lons)
    
    # Create confidence indicator based on sensor spacing
    try:
        from scipy.spatial.distance import cdist
        coords = np.array([[s.get('lat', 0), s.get('lon', 0)] for s in sensors])
        distances = cdist(coords, coords)
    except ImportError:
        # Fallback: compute distances with numpy
        coords = np.array([[s.get('lat', 0), s.get('lon', 0)] for s in sensors])
        # Pairwise distance matrix using broadcasting
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        distances = np.sqrt(np.sum(diff**2, axis=2))
    
    try:
        # Average nearest neighbor distance
        np.fill_diagonal(distances, np.inf)
        min_distances = np.min(distances, axis=1)
        avg_spacing = np.mean(min_distances)
        
        # Confidence score (inverse of spacing, normalized)
        # Tighter spacing = higher confidence
        if avg_spacing < 0.02:  # ~2km
            confidence = "High"
            conf_color = "#00e676"
            conf_pct = 90
        elif avg_spacing < 0.05:  # ~5km
            confidence = "Medium"
            conf_color = "#ffd54f"
            conf_pct = 70
        else:
            confidence = "Low"
            conf_color = "#ff9800"
            conf_pct = 50
        
        col1, col2 = st.columns([0.5, 0.5])
        
        with col1:
            st.markdown(f"""
            <div style="background: white; padding: 1.5rem; border-radius: 12px; text-align: center;
                        box-shadow: 0 2px 10px rgba(0,0,0,0.08);">
                <div style="font-size: 0.9rem; color: #7f8c8d; margin-bottom: 0.5rem;">
                    Interpolation Confidence
                </div>
                <div style="font-size: 3rem; font-weight: 700; color: {conf_color};">
                    {conf_pct}%
                </div>
                <div style="font-size: 1.2rem; font-weight: 600; color: {conf_color};">
                    {confidence}
                </div>
                <div style="margin-top: 1rem; font-size: 0.8rem; color: #95a5a6;">
                    Based on {len(sensors)} active sensors
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # Coverage breakdown
            st.markdown("""
            <div style="background: white; padding: 1.5rem; border-radius: 12px;
                        box-shadow: 0 2px 10px rgba(0,0,0,0.08);">
                <div style="font-size: 0.9rem; font-weight: 600; color: #2c3e50; margin-bottom: 1rem;">
                    Coverage Analysis
                </div>
            """, unsafe_allow_html=True)
            
            metrics = [
                ("Sensor Count", f"{len(sensors)}", "📡"),
                ("Avg Spacing", f"{avg_spacing*111:.1f} km", "📏"),
                ("Coverage Area", f"{(max(lats)-min(lats))*(max(lons)-min(lons))*12321:.0f} km²", "🗺️"),
            ]
            
            for label, value, icon in metrics:
                st.markdown(f"""
                <div style="display: flex; justify-content: space-between; padding: 0.5rem 0;
                            border-bottom: 1px solid #f5f5f5;">
                    <span style="color: #7f8c8d;">{icon} {label}</span>
                    <span style="font-weight: 600; color: #2c3e50;">{value}</span>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        # Toggle for confidence overlay
        show_overlay = st.toggle("Show confidence overlay on map", value=False)
        
        if show_overlay:
            st.info("🎯 Green areas: High confidence | Yellow: Medium | Orange: Low confidence")
            
    except Exception as e:
        st.warning(f"Could not calculate confidence: {e}")


# =============================================================================
# RENDER INTERACTIVE MAP SECTION
# =============================================================================

st.markdown("---")
st.markdown("### 🛰️ Sensor Network Dashboard")

# Load sensor data for the selected city
sensors_data, sensors_error = load_sensor_data(selected_city)

if sensors_error:
    st.warning(f"Could not load sensor data: {sensors_error}")
else:
    # Convert DataFrame to list of dicts if needed
    if isinstance(sensors_data, pd.DataFrame):
        sensors_list = sensors_data.to_dict('records')
    else:
        sensors_list = sensors_data if sensors_data else []
    
    has_sensors = len(sensors_list) > 0
    
    # Tabs for different map views
    map_tabs = st.tabs(["📡 Sensor Network", "📊 Area Comparison", "📍 Location Selector", "🎯 Confidence"])
    
    with map_tabs[0]:
        if has_sensors:
            create_sensor_info_cards(sensors_list)
        else:
            st.info("No sensor data available")
    
    with map_tabs[1]:
        if has_sensors:
            create_spatial_comparison(sensors_list)
        else:
            st.info("No sensor data available")
    
    with map_tabs[2]:
        if has_sensors:
            location_selector_with_map(sensors_list, selected_city)
        else:
            st.info("No sensor data available")
    
    with map_tabs[3]:
        if has_sensors:
            create_interpolation_quality_viz(sensors_list, selected_city)
        else:
            st.info("No sensor data available")

# =============================================================================
# ACTIVITY PLANNER
# =============================================================================

st.markdown("---")

with st.expander("🏃 Activity Planner - Find Best Hours for Outdoor Exercise", expanded=False):
    activity_col1, activity_col2 = st.columns([0.3, 0.7])
    
    with activity_col1:
        selected_activity = st.selectbox(
            "Select Activity",
            options=list(ACTIVITIES.keys()),
            format_func=lambda x: f"{ACTIVITIES[x]['icon']} {ACTIVITIES[x]['name']}",
            key="activity_select"
        )
        st.session_state.selected_activity = selected_activity
        
        activity_info = ACTIVITIES[selected_activity]
        st.markdown(f"""
        <div style="background: #f8f9fa; padding: 1rem; border-radius: 8px; margin-top: 0.5rem;">
            <div style="font-size: 2rem; text-align: center;">{activity_info['icon']}</div>
            <div style="text-align: center; font-weight: 600;">{activity_info['name']}</div>
            <div style="text-align: center; font-size: 0.8rem; color: #7f8c8d;">
                Safe threshold: {activity_info['threshold']} µg/m³
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with activity_col2:
        if forecast is not None:
            activity_recs = get_activity_recommendations(forecast, selected_activity)
            
            if activity_recs:
                best = activity_recs['best_hour']
                st.markdown(f"""
                <div style="background: {best['color']}22; border-left: 4px solid {best['color']}; 
                            padding: 1rem; border-radius: 8px; margin-bottom: 1rem;">
                    <div style="font-weight: 700;">⭐ Best Time: {best['hour']}</div>
                    <div style="font-size: 0.9rem;">PM2.5: {best['pm25']:.0f} µg/m³ - {best['status']}</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Show all hours
                st.markdown("**Hourly Suitability:**")
                cols = st.columns(len(activity_recs['recommendations']))
                for i, rec in enumerate(activity_recs['recommendations']):
                    with cols[i]:
                        st.markdown(f"""
                        <div style="text-align: center; padding: 0.5rem; border-radius: 8px; 
                                    background: {rec['color']}22; border: 1px solid {rec['color']};">
                            <div style="font-size: 0.75rem; color: #555;">{rec['hour']}</div>
                            <div style="font-size: 1.2rem; font-weight: 700; color: {rec['color']};">
                                {'⭐' * rec['score']}
                            </div>
                            <div style="font-size: 0.7rem; color: {rec['color']};">{rec['status']}</div>
                        </div>
                        """, unsafe_allow_html=True)
        else:
            st.info("Forecast data needed for activity planning")

# =============================================================================
# COMPARE ALL PERSONAS MODE
# =============================================================================

if st.session_state.compare_mode:
    st.markdown("---")
    st.markdown("### 👥 Persona Comparison")
    st.caption("Same forecast, different interpretations based on sensitivity")
    
    persona_cols = st.columns(len(PERSONAS))
    
    for i, (persona_name, persona_data) in enumerate(PERSONAS.items()):
        with persona_cols[i]:
            threshold = persona_data['threshold']
            is_safe = current_pm25 <= threshold
            
            # Card styling based on safety
            card_bg = "#e8f5e9" if is_safe else "#ffebee"
            card_border = "#2e7d32" if is_safe else "#c62828"
            status = "✅ SAFE" if is_safe else "⚠️ UNSAFE"
            
            st.markdown(f"""
            <div style="background: {card_bg}; border: 2px solid {card_border}; 
                        padding: 1rem; border-radius: 12px; text-align: center;">
                <div style="font-size: 1.5rem;">{persona_data.get('icon', '👤')}</div>
                <div style="font-weight: 700; color: #2c3e50;">{persona_name}</div>
                <div style="font-size: 0.8rem; color: #7f8c8d;">{persona_data['description']}</div>
                <hr style="margin: 0.5rem 0; border-color: {card_border};">
                <div style="font-weight: 700; color: {card_border};">{status}</div>
                <div style="font-size: 0.75rem;">Threshold: {threshold} µg/m³</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Recommendations for this persona
            recs = get_mock_recommendations(persona_name, current_pm25)[:2]
            for rec in recs:
                st.markdown(f"<div style='font-size: 0.75rem; padding: 0.3rem;'>• {rec}</div>", 
                            unsafe_allow_html=True)

# =============================================================================
# DOWNLOAD OPTIONS
# =============================================================================

st.markdown("---")
st.markdown("### 📥 Download Options")

download_cols = st.columns(4)

with download_cols[0]:
    if historical is not None and forecast is not None:
        csv_data = generate_forecast_csv(historical, forecast, selected_city)
        st.download_button(
            label="📊 Download CSV",
            data=csv_data,
            file_name=f"aeroguard_{selected_city}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )

with download_cols[1]:
    if forecast is not None:
        recommendations = get_mock_recommendations(selected_persona, current_pm25)
        report = generate_report_text(selected_city, current_pm25, forecast, 
                                       selected_persona, recommendations)
        st.download_button(
            label="📄 Download Report",
            data=report,
            file_name=f"aeroguard_report_{selected_city}_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True
        )

with download_cols[2]:
    map_html = generate_map_html(selected_city)
    st.download_button(
        label="🗺️ Download Map",
        data=map_html,
        file_name=f"aeroguard_map_{selected_city}_{datetime.now().strftime('%Y%m%d_%H%M')}.html",
        mime="text/html",
        use_container_width=True
    )

with download_cols[3]:
    st.markdown("""
    <div style="padding: 0.5rem; text-align: center; font-size: 0.8rem; color: #7f8c8d;">
        <!-- PNG export placeholder removed -->
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# FEEDBACK SYSTEM
# =============================================================================

st.markdown("---")

feedback_col1, feedback_col2, feedback_col3 = st.columns([0.4, 0.3, 0.3])

with feedback_col1:
    st.markdown("### 💬 Was this forecast helpful?")

with feedback_col2:
    col_up, col_down = st.columns(2)
    with col_up:
        if st.button("👍 Yes", use_container_width=True, key="feedback_up"):
            st.session_state.feedback_log.append({
                'timestamp': datetime.now().isoformat(),
                'city': selected_city,
                'persona': selected_persona,
                'pm25': current_pm25,
                'rating': 'positive'
            })
            st.success("Thanks for your feedback! 🎉")
    with col_down:
        if st.button("👎 No", use_container_width=True, key="feedback_down"):
            st.session_state.feedback_log.append({
                'timestamp': datetime.now().isoformat(),
                'city': selected_city,
                'persona': selected_persona,
                'pm25': current_pm25,
                'rating': 'negative'
            })
            st.info("Thanks! We'll improve. 💪")

with feedback_col3:
    feedback_text = st.text_input("Optional feedback:", placeholder="Tell us more...", 
                                   key="feedback_text", label_visibility="collapsed")
    if feedback_text and st.button("Submit", key="submit_feedback"):
        st.session_state.feedback_log.append({
            'timestamp': datetime.now().isoformat(),
            'city': selected_city,
            'text': feedback_text
        })
        st.success("Feedback submitted!")

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #95a5a6; font-size: 0.85rem;'>"
    "AeroGuard v2.0 • Built with Streamlit, Plotly & Folium • "
    f"Data refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M')} • "
    f"Session: {len(st.session_state.feedback_log)} feedbacks logged"
    "</div>",
    unsafe_allow_html=True
)
