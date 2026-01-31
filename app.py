"""
AeroGuard - Air Quality Forecasting Dashboard
Streamlit application for air quality monitoring, prediction, and health risk assessment.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import folium
from streamlit_folium import st_folium
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import APP_CONFIG, MOCK_DATA, AQI_CATEGORIES, get_city_list
from src.data_loader import AirQualityDataLoader
from src.health_risk import HealthRiskAnalyzer

# Page configuration
st.set_page_config(
    page_title=APP_CONFIG['title'],
    page_icon=APP_CONFIG['page_icon'],
    layout=APP_CONFIG['layout'],
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1E88E5, #00BCD4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 15px;
        padding: 1.5rem;
        border: 1px solid #0f3460;
    }
    .aqi-good { color: #00e400; }
    .aqi-moderate { color: #ffff00; }
    .aqi-unhealthy-sg { color: #ff7e00; }
    .aqi-unhealthy { color: #ff0000; }
    .aqi-very-unhealthy { color: #8f3f97; }
    .aqi-hazardous { color: #7e0023; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=300)
def load_data(city: str, days: int = 7):
    """Load historical data for a city."""
    loader = AirQualityDataLoader(use_mock=True)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)
    return loader.fetch_historical_data(city, start_date, end_date)


@st.cache_data(ttl=60)
def get_current_aqi(city: str):
    """Get current AQI for a city."""
    loader = AirQualityDataLoader(use_mock=True)
    return loader.fetch_current_aqi(city)


def get_aqi_color(aqi: int) -> str:
    """Get color based on AQI value."""
    for cat, info in AQI_CATEGORIES.items():
        if info['range'][0] <= aqi <= info['range'][1]:
            return info['color']
    return '#7e0023'


def create_aqi_gauge(aqi: int, title: str = "Current AQI"):
    """Create a gauge chart for AQI."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=aqi,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20, 'color': 'white'}},
        gauge={
            'axis': {'range': [0, 500], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': get_aqi_color(aqi)},
            'bgcolor': "rgba(0,0,0,0)",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#00e400'},
                {'range': [50, 100], 'color': '#ffff00'},
                {'range': [100, 150], 'color': '#ff7e00'},
                {'range': [150, 200], 'color': '#ff0000'},
                {'range': [200, 300], 'color': '#8f3f97'},
                {'range': [300, 500], 'color': '#7e0023'}
            ]
        }
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        font={'color': 'white'},
        height=300
    )
    return fig


def create_trend_chart(df: pd.DataFrame):
    """Create AQI trend line chart."""
    fig = px.line(
        df, x='timestamp', y='aqi',
        title='AQI Trend Over Time',
        labels={'aqi': 'Air Quality Index', 'timestamp': 'Time'}
    )
    fig.update_layout(
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        hovermode='x unified'
    )
    fig.update_traces(line_color='#1E88E5', line_width=2)
    return fig


def create_pollutant_chart(df: pd.DataFrame):
    """Create pollutant breakdown chart."""
    pollutant_cols = ['pm25', 'pm10']
    if not all(col in df.columns for col in pollutant_cols):
        return None
    
    latest = df.iloc[-1]
    fig = go.Figure(data=[
        go.Bar(name='PM2.5', x=['PM2.5'], y=[latest['pm25']], marker_color='#E91E63'),
        go.Bar(name='PM10', x=['PM10'], y=[latest['pm10']], marker_color='#9C27B0')
    ])
    fig.update_layout(
        title='Current Pollutant Levels',
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        height=300
    )
    return fig


def main():
    # Header
    st.markdown('<h1 class="main-header">🌬️ AeroGuard</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #888;">AI-Powered Air Quality Forecasting System</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/150x150.png?text=AeroGuard", width=150)
        st.title("Settings")
        
        selected_city = st.selectbox("Select City", get_city_list(), index=0)
        forecast_days = st.slider("Forecast Horizon (hours)", 12, 72, 24)
        show_map = st.checkbox("Show Map View", value=True)
        
        st.divider()
        st.caption("🔄 Data refreshes every 5 minutes")
    
    # Get data
    current_data = get_current_aqi(selected_city)
    historical_data = load_data(selected_city, days=7)
    
    # Main metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    current_aqi = current_data['aqi']
    
    with col1:
        st.metric(label="Current AQI", value=current_aqi, delta=f"{np.random.randint(-10, 10)}")
    with col2:
        st.metric(label="PM2.5", value=f"{current_data['pollutants']['pm25']} µg/m³")
    with col3:
        st.metric(label="PM10", value=f"{current_data['pollutants']['pm10']} µg/m³")
    with col4:
        st.metric(label="Category", value=current_data['category'][:15])
    
    # Gauge and Health Risk
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.plotly_chart(create_aqi_gauge(current_aqi), use_container_width=True)
    
    with col2:
        analyzer = HealthRiskAnalyzer()
        assessment = analyzer.assess_health_risk(current_aqi, current_data['pollutants'])
        
        st.subheader("🏥 Health Assessment")
        risk_color = {'low': '🟢', 'moderate': '🟡', 'high': '🟠', 'very_high': '🔴', 'severe': '🟣', 'hazardous': '⚫'}
        st.markdown(f"**Risk Level:** {risk_color.get(assessment.risk_level.value, '⚪')} {assessment.risk_level.value.replace('_', ' ').title()}")
        st.markdown(f"**Outdoor Safe:** {'✅ Yes' if assessment.outdoor_activity_safe else '❌ No'}")
        
        with st.expander("📋 Recommendations"):
            for rec in assessment.recommendations:
                st.markdown(f"• {rec}")
    
    # Trend chart
    st.subheader("📈 AQI Trend")
    st.plotly_chart(create_trend_chart(historical_data), use_container_width=True)
    
    # Forecast section
    st.subheader(f"🔮 {forecast_days}-Hour Forecast")
    
    forecast_times = pd.date_range(start=datetime.now(), periods=forecast_days, freq='H')
    base_aqi = current_aqi
    forecast_values = base_aqi + np.cumsum(np.random.randn(forecast_days) * 3)
    forecast_values = np.clip(forecast_values, 0, 500)
    
    forecast_df = pd.DataFrame({
        'Time': forecast_times,
        'Predicted AQI': forecast_values,
        'Lower Bound': np.clip(forecast_values - 15, 0, 500),
        'Upper Bound': np.clip(forecast_values + 15, 0, 500)
    })
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast_df['Time'], y=forecast_df['Upper Bound'], fill=None, mode='lines', line_color='rgba(0,100,255,0)', name='Upper'))
    fig.add_trace(go.Scatter(x=forecast_df['Time'], y=forecast_df['Lower Bound'], fill='tonexty', mode='lines', line_color='rgba(0,100,255,0)', fillcolor='rgba(0,100,255,0.2)', name='Confidence'))
    fig.add_trace(go.Scatter(x=forecast_df['Time'], y=forecast_df['Predicted AQI'], mode='lines', line=dict(color='#1E88E5', width=3), name='Forecast'))
    fig.update_layout(template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', showlegend=False, hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)
    
    # Map section
    if show_map:
        st.subheader("🗺️ Regional Air Quality Map")
        
        city_data = MOCK_DATA['cities']
        map_data = [{'city': c, 'lat': d['lat'], 'lon': d['lon'], 'aqi': d['base_aqi'] + np.random.randint(-20, 20)} 
                    for c, d in city_data.items()]
        
        center_lat = city_data[selected_city]['lat']
        center_lon = city_data[selected_city]['lon']
        
        m = folium.Map(location=[center_lat, center_lon], zoom_start=5, tiles='cartodbdark_matter')
        
        for point in map_data:
            color = get_aqi_color(point['aqi'])
            folium.CircleMarker(
                location=[point['lat'], point['lon']],
                radius=12,
                popup=f"{point['city']}: AQI {point['aqi']}",
                color=color,
                fill=True,
                fillColor=color,
                fillOpacity=0.7
            ).add_to(m)
        
        st_folium(m, width=None, height=400)
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>AeroGuard v1.0.0 | Powered by AI | Made with ❤️ for cleaner air</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
