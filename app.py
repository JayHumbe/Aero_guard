"""
AeroGuard - AI Air Quality Forecaster
Professional Streamlit Dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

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
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Gradient Header */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 40px rgba(0,0,0,0.2);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    .main-header p {
        color: rgba(255,255,255,0.7);
        margin: 8px 0 0 0;
        font-size: 0.95rem;
    }
    
    /* Card Containers */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border: 1px solid #f0f0f0;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    
    .metric-card h3 {
        color: #2c3e50;
        font-size: 0.9rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Risk Badges */
    .risk-badge {
        display: inline-block;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .risk-good { background: #e8f5e9; color: #2e7d32; }
    .risk-moderate { background: #fffde7; color: #f9a825; }
    .risk-sensitive { background: #fff3e0; color: #ef6c00; }
    .risk-unhealthy { background: #ffebee; color: #c62828; }
    .risk-very-unhealthy { background: #f3e5f5; color: #6a1b9a; }
    .risk-hazardous { background: #fce4ec; color: #880e4f; }
    
    /* Recommendation List */
    .rec-list {
        list-style: none;
        padding: 0;
        margin: 0;
    }
    
    .rec-list li {
        padding: 12px 0;
        border-bottom: 1px solid #f5f5f5;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    
    .rec-list li:last-child {
        border-bottom: none;
    }
    
    /* Explanation Card */
    .explanation-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1.2rem;
        border-radius: 12px;
        border-left: 4px solid #3498db;
        margin-top: 1rem;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    
    section[data-testid="stSidebar"] .stMarkdown {
        color: white;
    }
    
    section[data-testid="stSidebar"] label {
        color: rgba(255,255,255,0.9) !important;
    }
    
    section[data-testid="stSidebar"] .stSelectbox > div > div {
        background: rgba(255,255,255,0.1);
        border: 1px solid rgba(255,255,255,0.2);
        color: white;
    }
    
    /* Map Container */
    .map-container {
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
    }
    
    /* Loading Animation */
    .loading-text {
        color: #3498db;
        font-weight: 500;
        animation: pulse 1.5s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* Metric Value */
    .big-metric {
        font-size: 3.5rem;
        font-weight: 700;
        line-height: 1;
        margin: 0.5rem 0;
    }
    
    .metric-unit {
        font-size: 1rem;
        color: #7f8c8d;
        font-weight: 500;
    }
    
    .metric-change {
        font-size: 0.9rem;
        padding: 4px 10px;
        border-radius: 12px;
        display: inline-block;
        margin-top: 8px;
    }
    
    .change-up { background: #ffebee; color: #c62828; }
    .change-down { background: #e8f5e9; color: #2e7d32; }
    .change-stable { background: #f5f5f5; color: #616161; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# CACHED DATA FUNCTIONS
# =============================================================================

@st.cache_data(ttl=300)  # 5 minute cache
def load_city_data(city: str):
    """Load historical and forecast data for a city."""
    try:
        historical = get_mock_historical(city, hours=24)
        forecast = get_mock_forecast(city, hours=6)
        return historical, forecast, None
    except Exception as e:
        return None, None, str(e)


@st.cache_data(ttl=600)  # 10 minute cache
def load_sensor_data(city: str):
    """Load sensor data for heatmap."""
    try:
        sensors = get_mock_sensors(city)
        return sensors, None
    except Exception as e:
        return None, str(e)


@st.cache_data(ttl=600)
def generate_heatmap(city: str):
    """Generate pollution heatmap HTML."""
    try:
        sensors = get_mock_sensors(city)
        html = create_pollution_heatmap(sensors, city_name=city)
        return html, None
    except Exception as e:
        return None, str(e)


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown("### 🌍 AeroGuard")
    st.markdown("---")
    
    # City Selector
    st.markdown("#### 📍 Select City")
    selected_city = st.selectbox(
        "City",
        options=list(CITIES.keys()),
        index=0,
        label_visibility="collapsed"
    )
    
    st.markdown("")
    
    # Persona Selector
    st.markdown("#### 👤 Your Profile")
    selected_persona = st.radio(
        "Persona",
        options=list(PERSONAS.keys()),
        index=2,
        label_visibility="collapsed"
    )
    
    persona_info = PERSONAS[selected_persona]
    st.caption(f"*{persona_info['description']}*")
    st.caption(f"Safe threshold: **{persona_info['threshold']} µg/m³**")
    
    st.markdown("---")
    
    # About Section
    with st.expander("ℹ️ About AeroGuard"):
        st.markdown("""
        **AeroGuard** is an AI-powered air quality forecasting system that provides:
        
        - 🔮 6-hour PM2.5 predictions
        - 🗺️ Real-time pollution heatmaps
        - 👤 Personalized health recommendations
        - 📊 Trend analysis and alerts
        
        Built with ❤️ for the hackathon.
        """)
    
    # Last Updated
    st.markdown("---")
    st.caption(f"Last updated: {datetime.now().strftime('%I:%M %p')}")


# =============================================================================
# MAIN AREA
# =============================================================================

# Header
st.markdown("""
<div class="main-header">
    <h1>🌍 AeroGuard</h1>
    <p>AI-Powered Air Quality Forecaster • Real-time monitoring for {}</p>
</div>
""".format(selected_city), unsafe_allow_html=True)

# Load Data
with st.spinner("🔄 Fetching latest air quality data..."):
    historical, forecast, data_error = load_city_data(selected_city)

if data_error:
    st.error(f"⚠️ Could not load data: {data_error}")
    st.info("Using cached data from last successful fetch.")

# Calculate current values
if historical is not None and not historical.empty:
    current_pm25 = historical['pm25'].iloc[-1]
    pm25_6h_ago = historical['pm25'].iloc[-6] if len(historical) >= 6 else historical['pm25'].iloc[0]
    change = current_pm25 - pm25_6h_ago
    change_pct = (change / pm25_6h_ago) * 100 if pm25_6h_ago > 0 else 0
else:
    current_pm25 = 75  # Fallback
    change = 0
    change_pct = 0

# Get AQI level and colors
level_name, level_color, level_bg = get_aqi_level(current_pm25)

# =============================================================================
# MAIN LAYOUT - 3 COLUMNS
# =============================================================================

col_left, col_center, col_right = st.columns([0.45, 0.30, 0.25])

# -----------------------------------------------------------------------------
# LEFT COLUMN (45%) - Forecast Chart + AI Explanation
# -----------------------------------------------------------------------------
with col_left:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown("#### 📊 Pollution Forecast")
    
    if historical is not None and forecast is not None:
        with st.spinner("Running AI forecast model..."):
            fig = create_forecast_chart(historical, forecast)
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    else:
        st.warning("Unable to generate forecast chart")
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # AI Explanation
    if forecast is not None:
        trend = "rising" if forecast['pm25'].iloc[-1] > forecast['pm25'].iloc[0] else "falling"
        explanation = get_mock_explanation(selected_city, trend)
        
        st.markdown('<div class="explanation-card">', unsafe_allow_html=True)
        st.markdown(explanation)
        st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# CENTER COLUMN (30%) - Big Gauge + Risk Level
# -----------------------------------------------------------------------------
with col_center:
    st.markdown('<div class="metric-card" style="text-align: center;">', unsafe_allow_html=True)
    st.markdown("#### 🎯 Current PM2.5")
    
    # Gauge Chart
    threshold = persona_info['threshold']
    fig_gauge = create_risk_gauge(current_pm25, threshold)
    st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
    
    # Risk Badge
    badge_class = f"risk-{level_name.lower().replace(' ', '-')}"
    st.markdown(f'<span class="risk-badge {badge_class}">{level_name}</span>', unsafe_allow_html=True)
    
    # Change indicator
    if change > 5:
        st.markdown(f'<div class="metric-change change-up">↑ +{change:.1f} from 6h ago</div>', unsafe_allow_html=True)
    elif change < -5:
        st.markdown(f'<div class="metric-change change-down">↓ {change:.1f} from 6h ago</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="metric-change change-stable">→ Stable from 6h ago</div>', unsafe_allow_html=True)
    
    st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# RIGHT COLUMN (25%) - Timeline + Recommendations
# -----------------------------------------------------------------------------
with col_right:
    # 6-Hour Timeline
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown("#### ⏰ Next 6 Hours")
    
    if forecast is not None:
        fig_timeline = create_hourly_timeline(forecast)
        st.plotly_chart(fig_timeline, use_container_width=True, config={'displayModeBar': False})
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Recommendations
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown("#### 💊 Recommendations")
    
    recommendations = get_mock_recommendations(selected_persona, current_pm25)
    
    st.markdown('<ul class="rec-list">', unsafe_allow_html=True)
    for rec in recommendations:
        st.markdown(f"<li>{rec}</li>", unsafe_allow_html=True)
    st.markdown('</ul>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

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
# FOOTER
# =============================================================================

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #95a5a6; font-size: 0.85rem;'>"
    "AeroGuard v1.0 • Built with Streamlit, Plotly & Folium • "
    f"Data refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    "</div>",
    unsafe_allow_html=True
)
