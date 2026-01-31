"""
Visualization Library for AeroGuard Dashboard.
Provides professional, mobile-responsive Plotly charts for air quality monitoring.
"""

import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from datetime import datetime, timedelta

# =============================================================================
# CONSTANTS & THEMES
# =============================================================================

AQI_COLORS = {
    'Good': '#00e400',       # 0-50
    'Moderate': '#ffff00',   # 51-100
    'Sensitive': '#ff7e00',  # 101-150
    'Unhealthy': '#ff0000',  # 151-200
    'Very Unhealthy': '#8f3f97', # 201-300
    'Hazardous': '#7e0023'   # 301+
}

AQI_RANGES = [
    (0, 12, 'Good', AQI_COLORS['Good']),
    (12, 35.4, 'Moderate', AQI_COLORS['Moderate']),
    (35.4, 55.4, 'Sensitive', AQI_COLORS['Sensitive']),
    (55.4, 150.4, 'Unhealthy', AQI_COLORS['Unhealthy']),
    (150.4, 250.4, 'Very Unhealthy', AQI_COLORS['Very Unhealthy']),
    (250.4, 500, 'Hazardous', AQI_COLORS['Hazardous'])
]

def _apply_theme(fig: go.Figure) -> go.Figure:
    """Apply consistent clean styling to all charts."""
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Segoe UI, sans-serif", size=12, color="#0f172a"),
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified"
    )
    return fig

# =============================================================================
# CHART FUNCTIONS
# =============================================================================

def create_forecast_chart(
    historical: pd.DataFrame, 
    forecast: pd.DataFrame
) -> go.Figure:
    """
    Create a line chart showing historical data and future forecast.
    
    Args:
        historical: DataFrame with 'timestamp' and 'pm25' columns (past 24h)
        forecast: DataFrame with 'timestamp', 'pm25', 'lower_ci', 'upper_ci' (next 6h)
    """
    fig = go.Figure()
    
    # 1. Background Risk Zones
    # We'll add shapes for AQI levels that span the entire x-axis
    start_time = historical['timestamp'].min()
    end_time = forecast['timestamp'].max()
    
    # Add colored background bands
    shapes = []
    for low, high, label, color in AQI_RANGES:
        shapes.append(dict(
            type="rect",
            xref="x", yref="y",
            x0=start_time, x1=end_time,
            y0=low, y1=high,
            fillcolor=color,
            opacity=0.1,
            layer="below",
            line_width=0,
        ))
    
    fig.update_layout(shapes=shapes)
    
    # 2. Confidence Interval (Forecast only)
    if 'lower_ci' in forecast.columns and 'upper_ci' in forecast.columns:
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast['timestamp'], forecast['timestamp'][::-1]]),
            y=pd.concat([forecast['upper_ci'], forecast['lower_ci'][::-1]]),
            fill='toself',
            fillcolor='rgba(0, 100, 255, 0.1)',
            line=dict(color='rgba(255,255,255,0)'),
            hoverinfo="skip",
            showlegend=True,
            name='Confidence Interval'
        ))

    # 3. Historical Data Line
    fig.add_trace(go.Scatter(
        x=historical['timestamp'],
        y=historical['pm25'],
        mode='lines',
        name='Historical',
        line=dict(color='#2c3e50', width=2),
        hovertemplate='%{y:.1f} µg/m³<extra></extra>'
    ))
    
    # 4. Forecast Data Line (Dashed)
    fig.add_trace(go.Scatter(
        x=forecast['timestamp'],
        y=forecast['pm25'],
        mode='lines',
        name='Forecast',
        line=dict(color='#2980b9', width=2, dash='dash'),
        hovertemplate='%{y:.1f} µg/m³ (Predicted)<extra></extra>'
    ))
    
    # 5. "NOW" Marker
    current_time = historical['timestamp'].max()
    current_val = historical['pm25'].iloc[-1]
    
    fig.add_vline(
        x=current_time, 
        line_width=1, 
        line_dash="dot", 
        line_color="#e74c3c"
    )
    
    fig.add_annotation(
        x=current_time,
        y=current_val,
        text="NOW",
        showarrow=True,
        arrowhead=1,
        ax=0,
        ay=-40,
        font=dict(color="#e74c3c", weight="bold")
    )
    
    # Layout adjustments
    fig.update_layout(
        title=dict(text="Pollution Trend & Forecast", x=0.01, font=dict(color="#0f172a")),
        yaxis=dict(
            title=dict(text="PM2.5 (µg/m³)", font=dict(color="#0f172a")),
            range=[0, max(200, historical['pm25'].max()*1.2)],
            tickfont=dict(color="#0f172a"),
            title_font=dict(color="#0f172a")
        ),
        xaxis=dict(
            showgrid=False,
            tickfont=dict(color="#0f172a"),
            title_font=dict(color="#0f172a")
        ),
        legend=dict(
            orientation="h", 
            yanchor="bottom", y=1.02, 
            xanchor="right", x=1,
            font=dict(color="#0f172a")
        ),
        font=dict(color="#0f172a")
    )
    
    return _apply_theme(fig)


def create_risk_gauge(
    current_pm25: float, 
    persona_threshold: float = 35.0
) -> go.Figure:
    """
    Create a gauge chart showing current risk level.
    
    Args:
        current_pm25: Current PM2.5 value
        persona_threshold: User's personalized risk threshold (e.g. 12 for sensitive)
    """
    
    # Determine color based on threshold
    if current_pm25 <= persona_threshold:
        needle_color = "#27ae60"  # Safe
        status_text = "Generated Personal Safety Zone"
    else:
        needle_color = "#c0392b"  # Risk
        status_text = "Exceeds Your Safety Limit"
        
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = current_pm25,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': f"Current PM2.5<br><span style='font-size:0.6em;color:gray'>{status_text}</span>"},
        delta = {'reference': persona_threshold, 'increasing': {'color': "#c0392b"}, 'decreasing': {'color': "#27ae60"}},
        gauge = {
            'axis': {'range': [None, 300], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': needle_color, 'thickness': 0.2}, # Needle representation
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 12], 'color': AQI_COLORS['Good']},
                {'range': [12, 35.4], 'color': AQI_COLORS['Moderate']},
                {'range': [35.4, 55.4], 'color': AQI_COLORS['Sensitive']},
                {'range': [55.4, 150.4], 'color': AQI_COLORS['Unhealthy']},
                {'range': [150.4, 250.4], 'color': AQI_COLORS['Very Unhealthy']},
                {'range': [250.4, 300], 'color': AQI_COLORS['Hazardous']},
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': persona_threshold
            }
        }
    ))
    
    fig.update_layout(
        height=300, 
        margin=dict(l=40, r=40, t=60, b=40), # Increased margins
        paper_bgcolor="rgba(0,0,0,0)",
        font={'family': "Segoe UI", 'color': "#0f172a"}, 
        xaxis={'showgrid': False, 'zeroline': False, 'visible': False},
        yaxis={'showgrid': False, 'zeroline': False, 'visible': False}
    )
    
    return fig


def create_hourly_timeline(forecast_6h: pd.DataFrame) -> go.Figure:
    """
    Create a horizontal timeline heatmap for next 6 hours.
    
    Args:
        forecast_6h: DataFrame with 'timestamp' and 'pm25'
    """
    # Prepare data
    df = forecast_6h.copy().head(6)
    df['hour'] = df['timestamp'].dt.strftime('%I %p')
    
    # Assign colors
    colors = []
    risk_labels = []
    for val in df['pm25']:
        color = '#808080'
        label = 'Unknown'
        for low, high, l, c in AQI_RANGES:
            if low <= val <= high:
                color = c
                label = l
                break
        colors.append(color)
        risk_labels.append(label)
        
    fig = go.Figure()
    
    # Use Scatter marker to simulate blocks
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=[1] * len(df),
        mode='markers+text',
        marker=dict(
            symbol='square',
            size=45,
            color=colors,
            line=dict(width=1, color='white')
        ),
        text=df['hour'],
        textposition="top center",
        textfont=dict(color='#0f172a', size=11, weight='bold'), # Dark text for hours
        customdata=np.stack((df['pm25'], risk_labels), axis=-1),
        hovertemplate="<b>%{text}</b><br>PM2.5: %{customdata[0]:.1f}<br>Risk: %{customdata[1]}<extra></extra>",
        showlegend=False
    ))
    
    # Add values inside blocks (keep these based on background, but bold black usually works on light colors)
    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=[1] * len(df),
        mode='text',
        text=df['pm25'].round(0).astype(int),
        textfont=dict(color='black', size=11, weight='bold'), # Black text inside blocks
        hoverinfo='skip',
        showlegend=False
    ))
    
    fig.update_layout(
        title=dict(text="Hourly Forecast Risk", font=dict(color="#0f172a")),
        yaxis=dict(showticklabels=False, range=[0.8, 1.4], fixedrange=True),
        xaxis=dict(showgrid=False, range=[df['timestamp'].min() - timedelta(minutes=30), df['timestamp'].max() + timedelta(minutes=30)]),
        height=180,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color="#0f172a")
    )
    
    return fig


def create_comparison_bars(
    current_val: float, 
    forecast_vals: Dict[str, float]
) -> go.Figure:
    """
    Create comparison bar chart (Now vs +1h, +3h, +6h).
    
    Args:
        current_val: Current PM2.5
        forecast_vals: Dict with keys '1h', '3h', '6h' and values
    """
    labels = ['Now', '+1 Hour', '+3 Hours', '+6 Hours']
    values = [current_val, forecast_vals.get('1h', 0), forecast_vals.get('3h', 0), forecast_vals.get('6h', 0)]
    
    # Calculate % change
    changes = [0] + [(v - current_val) / current_val * 100 for v in values[1:]]
    text_labels = [f"{v:.0f}" for v in values]
    
    # Colors based on value increase/decrease relative to NOW (except NOW is gray)
    bar_colors = ['#95a5a6'] # Now is neutral
    for change in changes[1:]:
        if change > 5:
            bar_colors.append('#e74c3c') # Getting worse
        elif change < -5:
            bar_colors.append('#27ae60') # Getting better
        else:
            bar_colors.append('#f39c12') # Stable
            
    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=bar_colors,
        text=text_labels,
        textposition='auto',
        hovertemplate='%{x}<br>PM2.5: %{y:.1f}<extra></extra>'
    ))
    
    # Add % annotations on top
    for i, change in enumerate(changes):
        if i == 0: continue
        prefix = "+" if change > 0 else ""
        fig.add_annotation(
            x=labels[i],
            y=values[i],
            text=f"{prefix}{change:.0f}%",
            showarrow=False,
            yshift=15,
            font=dict(size=10, color=bar_colors[i])
        )

    fig.update_layout(
        title="Short-term Trend",
        yaxis=dict(title="PM2.5", showgrid=True, gridcolor='#eee'),
        xaxis=dict(showgrid=False),
        height=250,
        margin=dict(l=10, r=10, t=40, b=10)
    )
    
    return _apply_theme(fig)

if __name__ == "__main__":
    print("This module is intended to be imported by the Streamlit app.")
