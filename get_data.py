"""
AeroGuard Master Data Acquisition Script
=========================================
Downloads air quality data from OpenAQ API with weather data integration,
generates quality reports and visualizations.

Features:
- Interactive city selection menu
- 6 months of PM2.5 data from OpenAQ
- Sensor locations with coordinates
- Weather data integration
- Comprehensive data quality checks
- Visualization generation
- Rich console output with colors and progress bars

Usage:
    python get_data.py                     # Interactive mode
    python get_data.py --city Delhi        # Direct city selection
    python get_data.py --city Delhi --days 180
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime, timedelta
import json
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Try to import rich for colored output
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
    from rich import print as rprint
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False
    console = None

# Try to import visualization libraries
try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import numpy as np
    import pandas as pd
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import folium
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False

from src.data_loader import OpenAQDataLoader, WeatherDataFetcher

# =============================================================================
# CONFIGURATION
# =============================================================================

AVAILABLE_CITIES = {
    '1': {'name': 'Delhi', 'country': 'India', 'lat': 28.6139, 'lon': 77.2090, 
          'recommended': True, 'note': 'High pollution, many sensors'},
    '2': {'name': 'Beijing', 'country': 'China', 'lat': 39.9042, 'lon': 116.4074,
          'recommended': False, 'note': 'Major city with good coverage'},
    '3': {'name': 'Los Angeles', 'country': 'USA', 'lat': 34.0522, 'lon': -118.2437,
          'recommended': False, 'note': 'Moderate pollution levels'},
    '4': {'name': 'London', 'country': 'UK', 'lat': 51.5074, 'lon': -0.1278,
          'recommended': False, 'note': 'Low pollution, good data quality'},
    '5': {'name': 'Mumbai', 'country': 'India', 'lat': 19.0760, 'lon': 72.8777,
          'recommended': False, 'note': 'High pollution coastal city'},
}

COLORS = {
    'green': '\033[92m',
    'red': '\033[91m',
    'yellow': '\033[93m',
    'blue': '\033[94m',
    'cyan': '\033[96m',
    'magenta': '\033[95m',
    'white': '\033[97m',
    'bold': '\033[1m',
    'reset': '\033[0m'
}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def colored(text, color):
    """Return colored text (works even without rich)."""
    if RICH_AVAILABLE:
        return f"[{color}]{text}[/{color}]"
    return f"{COLORS.get(color, '')}{text}{COLORS['reset']}"


def print_colored(text, color='white'):
    """Print colored text."""
    if RICH_AVAILABLE:
        rprint(f"[{color}]{text}[/{color}]")
    else:
        print(f"{COLORS.get(color, '')}{text}{COLORS['reset']}")


def print_banner():
    """Print the application banner."""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║     🌬️  AeroGuard Data Acquisition Tool  🌬️                  ║
║     Air Quality Data Downloader with OpenAQ API              ║
╚══════════════════════════════════════════════════════════════╝
    """
    if RICH_AVAILABLE:
        console.print(Panel(
            "[bold cyan]🌬️  AeroGuard Data Acquisition Tool[/bold cyan]\n"
            "[white]Air Quality Data Downloader with OpenAQ API[/white]",
            border_style="cyan"
        ))
    else:
        print(colored(banner, 'cyan'))


def print_section(title, emoji="📋"):
    """Print a section header."""
    if RICH_AVAILABLE:
        console.print(f"\n[bold yellow]{emoji} {title}[/bold yellow]")
        console.print("[dim]" + "─" * 50 + "[/dim]")
    else:
        print(f"\n{colored(f'{emoji} {title}', 'yellow')}")
        print("-" * 50)


def print_success(text):
    """Print success message."""
    print_colored(f"✅ {text}", 'green')


def print_error(text):
    """Print error message."""
    print_colored(f"❌ {text}", 'red')


def print_warning(text):
    """Print warning message."""
    print_colored(f"⚠️  {text}", 'yellow')


def print_info(text):
    """Print info message."""
    print_colored(f"ℹ️  {text}", 'cyan')


# =============================================================================
# CITY SELECTION
# =============================================================================

def display_city_menu():
    """Display the city selection menu."""
    print_section("Select City", "🌍")
    
    if RICH_AVAILABLE:
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("#", style="dim", width=3)
        table.add_column("City", style="cyan", width=15)
        table.add_column("Country", width=10)
        table.add_column("Note", width=35)
        table.add_column("", width=12)
        
        for key, info in AVAILABLE_CITIES.items():
            rec = "⭐ RECOMMENDED" if info['recommended'] else ""
            table.add_row(key, info['name'], info['country'], info['note'], rec)
        
        table.add_row("6", "Custom", "—", "Enter your own city name", "")
        console.print(table)
    else:
        for key, info in AVAILABLE_CITIES.items():
            rec = " ⭐ RECOMMENDED" if info['recommended'] else ""
            print(f"  {key}. {info['name']:15} ({info['country']:6}) - {info['note']}{rec}")
        print(f"  6. Custom - Enter your own city name")
    
    print()


def select_city_interactive():
    """Interactive city selection."""
    display_city_menu()
    
    while True:
        try:
            choice = input("Enter your choice (1-6) [default: 1]: ").strip()
            
            if not choice or choice == '1':
                return AVAILABLE_CITIES['1']
            
            if choice in AVAILABLE_CITIES:
                return AVAILABLE_CITIES[choice]
            
            if choice == '6':
                custom_city = input("Enter city name: ").strip()
                if custom_city:
                    custom_lat = input("Enter latitude (or press Enter for auto): ").strip()
                    custom_lon = input("Enter longitude (or press Enter for auto): ").strip()
                    
                    return {
                        'name': custom_city,
                        'country': 'Custom',
                        'lat': float(custom_lat) if custom_lat else None,
                        'lon': float(custom_lon) if custom_lon else None,
                        'recommended': False,
                        'note': 'Custom city'
                    }
                print_error("City name cannot be empty.")
                continue
            
            print_error(f"Invalid choice. Please enter 1-6.")
            
        except KeyboardInterrupt:
            print("\n")
            print_warning("Cancelled by user.")
            sys.exit(0)
        except ValueError as e:
            print_error(f"Invalid input: {e}")


def select_days_interactive():
    """Interactive days selection."""
    print_section("Select Time Range", "📅")
    print("  Recommended: 180 days (6 months) for comprehensive analysis")
    print("  Options: 30 (1 month), 90 (3 months), 180 (6 months), 365 (1 year)")
    print()
    
    while True:
        try:
            choice = input("Enter number of days [default: 180]: ").strip()
            
            if not choice:
                return 180
            
            days = int(choice)
            if 7 <= days <= 365:
                return days
            
            print_error("Please enter a value between 7 and 365.")
            
        except ValueError:
            print_error("Invalid number. Using 180 days.")
            return 180


# =============================================================================
# DATA QUALITY CHECKS
# =============================================================================

def perform_quality_checks(df, city_name):
    """Perform comprehensive data quality checks."""
    print_section("Data Quality Analysis", "🔍")
    
    checks = {
        'total_records': len(df),
        'date_range': None,
        'missing_values': {},
        'outliers': {},
        'temporal_gaps': 0,
        'sensor_completeness': {},
        'overall_score': 0
    }
    
    # Date range
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        checks['date_range'] = {
            'start': df['timestamp'].min(),
            'end': df['timestamp'].max(),
            'days_covered': (df['timestamp'].max() - df['timestamp'].min()).days
        }
        print(f"  📅 Date Range: {checks['date_range']['start'].date()} to {checks['date_range']['end'].date()}")
        print(f"     Coverage: {checks['date_range']['days_covered']} days")
    
    # Missing values
    print("\n  📊 Missing Values:")
    for col in df.columns:
        missing = df[col].isna().sum()
        pct = (missing / len(df)) * 100
        checks['missing_values'][col] = {'count': int(missing), 'percentage': round(pct, 2)}
        
        if pct > 0:
            color = 'red' if pct > 20 else 'yellow' if pct > 5 else 'green'
            status = "🔴" if pct > 20 else "🟡" if pct > 5 else "🟢"
            print(f"     {status} {col}: {missing:,} ({pct:.1f}%)")
    
    if all(v['count'] == 0 for v in checks['missing_values'].values()):
        print_success("     No missing values!")
    
    # Outlier detection (PM2.5)
    pm25_col = None
    for col in ['pm25', 'value', 'PM2.5']:
        if col in df.columns:
            pm25_col = col
            break
    
    if pm25_col:
        print(f"\n  🎯 Outlier Detection ({pm25_col}):")
        negative = (df[pm25_col] < 0).sum()
        extreme = (df[pm25_col] > 500).sum()
        checks['outliers'] = {
            'negative': int(negative),
            'extreme_high': int(extreme),
            'flagged_total': int(negative + extreme)
        }
        
        if negative > 0:
            print_warning(f"     Negative values: {negative:,} records")
        if extreme > 0:
            print_warning(f"     Extreme values (>500): {extreme:,} records")
        if negative == 0 and extreme == 0:
            print_success("     No outliers detected!")
    
    # Temporal gaps
    if 'timestamp' in df.columns:
        print("\n  ⏰ Temporal Gap Analysis:")
        df_sorted = df.sort_values('timestamp')
        time_diff = df_sorted['timestamp'].diff()
        large_gaps = time_diff[time_diff > pd.Timedelta(hours=2)]
        checks['temporal_gaps'] = len(large_gaps)
        
        if len(large_gaps) > 0:
            print_warning(f"     Found {len(large_gaps)} gaps > 2 hours")
            max_gap = time_diff.max()
            print(f"     Largest gap: {max_gap}")
        else:
            print_success("     No significant temporal gaps!")
    
    # Sensor completeness
    if 'location' in df.columns or 'location_id' in df.columns:
        loc_col = 'location' if 'location' in df.columns else 'location_id'
        print(f"\n  📍 Sensor Analysis:")
        
        sensor_counts = df[loc_col].value_counts()
        total_expected = len(df) / len(sensor_counts)
        
        print(f"     Total sensors: {len(sensor_counts)}")
        print(f"     Most active: {sensor_counts.index[0]} ({sensor_counts.iloc[0]:,} records)")
        
        for sensor, count in sensor_counts.head(5).items():
            completeness = (count / sensor_counts.max()) * 100
            checks['sensor_completeness'][str(sensor)] = round(completeness, 1)
    
    # Overall quality score
    score = 100
    
    # Deduct for missing values
    avg_missing = np.mean([v['percentage'] for v in checks['missing_values'].values()])
    score -= min(30, avg_missing)
    
    # Deduct for outliers
    if checks['outliers'].get('flagged_total', 0) > 0:
        outlier_pct = (checks['outliers']['flagged_total'] / len(df)) * 100
        score -= min(20, outlier_pct * 2)
    
    # Deduct for gaps
    if checks['temporal_gaps'] > 0:
        gap_penalty = min(20, checks['temporal_gaps'] / 10)
        score -= gap_penalty
    
    checks['overall_score'] = max(0, round(score, 1))
    
    print(f"\n  🏆 Overall Data Quality Score: ", end="")
    if checks['overall_score'] >= 80:
        print_colored(f"{checks['overall_score']}/100 (Excellent)", 'green')
    elif checks['overall_score'] >= 60:
        print_colored(f"{checks['overall_score']}/100 (Good)", 'yellow')
    else:
        print_colored(f"{checks['overall_score']}/100 (Needs Improvement)", 'red')
    
    return checks


# =============================================================================
# VISUALIZATION GENERATION
# =============================================================================

def generate_visualizations(df, city_name, output_dir):
    """Generate all visualizations."""
    if not MATPLOTLIB_AVAILABLE:
        print_warning("matplotlib not installed. Skipping visualizations.")
        return
    
    print_section("Generating Visualizations", "📊")
    
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Find PM2.5 column
    pm25_col = None
    for col in ['pm25', 'value', 'PM2.5']:
        if col in df.columns:
            pm25_col = col
            break
    
    if pm25_col is None:
        print_warning("No PM2.5 column found. Limited visualizations.")
        return
    
    # Ensure timestamp is datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # 1. Time Series Plot
    print("  📈 Creating time series plot...")
    try:
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Resample to daily average
        df_daily = df.set_index('timestamp')[pm25_col].resample('D').mean()
        
        ax.plot(df_daily.index, df_daily.values, color='#3498db', linewidth=1.5, alpha=0.8)
        ax.fill_between(df_daily.index, df_daily.values, alpha=0.3, color='#3498db')
        
        # Add horizontal lines for AQI levels
        ax.axhline(y=12, color='green', linestyle='--', alpha=0.5, label='Good (<12)')
        ax.axhline(y=35, color='yellow', linestyle='--', alpha=0.5, label='Moderate (<35)')
        ax.axhline(y=55, color='orange', linestyle='--', alpha=0.5, label='Unhealthy Sensitive (<55)')
        ax.axhline(y=150, color='red', linestyle='--', alpha=0.5, label='Unhealthy (<150)')
        
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('PM2.5 (µg/m³)', fontsize=12)
        ax.set_title(f'{city_name} - Daily Average PM2.5 Levels', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Format x-axis
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'{city_name.lower()}_timeseries.png', dpi=150, bbox_inches='tight')
        plt.close()
        print_success(f"     Saved: {plots_dir / f'{city_name.lower()}_timeseries.png'}")
    except Exception as e:
        print_error(f"     Failed to create time series plot: {e}")
    
    # 2. Hourly Pattern Heatmap
    print("  🗓️  Creating hourly pattern heatmap...")
    try:
        df['hour'] = df['timestamp'].dt.hour
        df['dayofweek'] = df['timestamp'].dt.dayofweek
        
        pivot = df.pivot_table(values=pm25_col, index='dayofweek', columns='hour', aggfunc='mean')
        
        fig, ax = plt.subplots(figsize=(14, 6))
        im = ax.imshow(pivot.values, cmap='RdYlGn_r', aspect='auto')
        
        ax.set_xticks(range(24))
        ax.set_xticklabels([f'{h:02d}:00' for h in range(24)], rotation=45, ha='right')
        ax.set_yticks(range(7))
        ax.set_yticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
        
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('Day of Week', fontsize=12)
        ax.set_title(f'{city_name} - PM2.5 by Hour and Day of Week', fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax, label='PM2.5 (µg/m³)')
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'{city_name.lower()}_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        print_success(f"     Saved: {plots_dir / f'{city_name.lower()}_heatmap.png'}")
    except Exception as e:
        print_error(f"     Failed to create heatmap: {e}")
    
    # 3. Distribution Plot
    print("  📊 Creating distribution plot...")
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(df[pm25_col].dropna(), bins=50, color='#3498db', alpha=0.7, edgecolor='white')
        axes[0].axvline(df[pm25_col].mean(), color='red', linestyle='--', label=f'Mean: {df[pm25_col].mean():.1f}')
        axes[0].axvline(df[pm25_col].median(), color='green', linestyle='--', label=f'Median: {df[pm25_col].median():.1f}')
        axes[0].set_xlabel('PM2.5 (µg/m³)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('PM2.5 Distribution')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Box plot by day of week
        df['day_name'] = df['timestamp'].dt.day_name()
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        box_data = [df[df['day_name'] == day][pm25_col].dropna().values for day in day_order]
        bp = axes[1].boxplot(box_data, labels=['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], patch_artist=True)
        
        for patch in bp['boxes']:
            patch.set_facecolor('#3498db')
            patch.set_alpha(0.6)
        
        axes[1].set_xlabel('Day of Week')
        axes[1].set_ylabel('PM2.5 (µg/m³)')
        axes[1].set_title('PM2.5 by Day of Week')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'{city_name.lower()}_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()
        print_success(f"     Saved: {plots_dir / f'{city_name.lower()}_distribution.png'}")
    except Exception as e:
        print_error(f"     Failed to create distribution plot: {e}")
    
    # 4. Sensor Location Map
    if FOLIUM_AVAILABLE and 'latitude' in df.columns and 'longitude' in df.columns:
        print("  🗺️  Creating sensor location map...")
        try:
            # Get unique sensor locations
            sensors = df.groupby(['latitude', 'longitude']).agg({
                pm25_col: 'mean',
                'location' if 'location' in df.columns else 'location_id': 'first'
            }).reset_index()
            
            if len(sensors) > 0:
                center_lat = sensors['latitude'].mean()
                center_lon = sensors['longitude'].mean()
                
                m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles='cartodbpositron')
                
                for _, row in sensors.iterrows():
                    pm25_val = row[pm25_col]
                    
                    # Color based on PM2.5 level
                    if pm25_val < 12:
                        color = 'green'
                    elif pm25_val < 35:
                        color = 'orange'
                    elif pm25_val < 55:
                        color = 'red'
                    else:
                        color = 'darkred'
                    
                    loc_name = row.get('location', row.get('location_id', 'Unknown'))
                    
                    folium.CircleMarker(
                        location=[row['latitude'], row['longitude']],
                        radius=10,
                        popup=f"{loc_name}<br>Avg PM2.5: {pm25_val:.1f} µg/m³",
                        color=color,
                        fill=True,
                        fillOpacity=0.7
                    ).add_to(m)
                
                m.save(plots_dir / f'{city_name.lower()}_sensor_map.html')
                print_success(f"     Saved: {plots_dir / f'{city_name.lower()}_sensor_map.html'}")
        except Exception as e:
            print_error(f"     Failed to create sensor map: {e}")
    
    print_success(f"  All visualizations saved to: {plots_dir}")


# =============================================================================
# SAVE OUTPUTS
# =============================================================================

def save_outputs(df, city_info, quality_checks, output_dir, loader):
    """Save all output files."""
    print_section("Saving Output Files", "💾")
    
    city_name = city_info['name'].lower().replace(' ', '_')
    timestamp = datetime.now().strftime('%Y%m%d')
    
    # 1. Air Quality Data
    aq_path = output_dir / f"{city_name}_air_quality_{timestamp}.csv"
    df.to_csv(aq_path, index=False)
    print_success(f"  Air quality data: {aq_path}")
    
    # 2. Sensor Locations
    if 'latitude' in df.columns and 'longitude' in df.columns:
        sensors = df.groupby(['latitude', 'longitude']).agg({
            'location' if 'location' in df.columns else 'location_id': 'first',
            'pm25' if 'pm25' in df.columns else 'value': ['mean', 'count']
        }).reset_index()
        sensors.columns = ['latitude', 'longitude', 'location', 'avg_pm25', 'record_count']
        
        sensor_path = output_dir / f"{city_name}_sensor_locations.csv"
        sensors.to_csv(sensor_path, index=False)
        print_success(f"  Sensor locations: {sensor_path}")
    
    # 3. Weather Data (if available)
    weather_cols = ['temperature', 'humidity', 'wind_speed', 'wind_direction', 'pressure', 'precipitation', 'cloud_cover']
    available_weather_cols = [col for col in weather_cols if col in df.columns]
    
    if available_weather_cols:
        weather_df = df[['timestamp'] + available_weather_cols].drop_duplicates()
        weather_path = output_dir / f"{city_name}_weather_data.csv"
        weather_df.to_csv(weather_path, index=False)
        print_success(f"  Weather data: {weather_path}")
    
    # 4. Quality Report
    report_path = output_dir / "data_quality_report.txt"
    
    report_lines = [
        "=" * 70,
        f"  DATA QUALITY REPORT - {city_info['name'].upper()}",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 70,
        "",
        "📊 SUMMARY",
        "-" * 50,
        f"  Total Records: {quality_checks['total_records']:,}",
    ]
    
    if quality_checks['date_range']:
        report_lines.extend([
            f"  Date Range: {quality_checks['date_range']['start'].date()} to {quality_checks['date_range']['end'].date()}",
            f"  Days Covered: {quality_checks['date_range']['days_covered']}",
        ])
    
    report_lines.extend([
        f"  Quality Score: {quality_checks['overall_score']}/100",
        f"  Temporal Gaps (>2h): {quality_checks['temporal_gaps']}",
        "",
        "📋 MISSING VALUES",
        "-" * 50,
    ])
    
    for col, info in quality_checks['missing_values'].items():
        if info['percentage'] > 0:
            report_lines.append(f"  {col}: {info['count']:,} ({info['percentage']:.1f}%)")
    
    if all(v['count'] == 0 for v in quality_checks['missing_values'].values()):
        report_lines.append("  ✅ No missing values!")
    
    report_lines.extend([
        "",
        "🎯 OUTLIERS",
        "-" * 50,
        f"  Negative values: {quality_checks['outliers'].get('negative', 0)}",
        f"  Extreme high (>500): {quality_checks['outliers'].get('extreme_high', 0)}",
        "",
        "📍 SENSOR COMPLETENESS (Top 5)",
        "-" * 50,
    ])
    
    for sensor, completeness in list(quality_checks['sensor_completeness'].items())[:5]:
        report_lines.append(f"  {sensor}: {completeness}%")
    
    report_lines.extend([
        "",
        "=" * 70,
        "  End of Report",
        "=" * 70,
    ])
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))
    
    print_success(f"  Quality report: {report_path}")
    
    # 5. JSON Report
    json_report = {
        'city': city_info['name'],
        'generated_at': datetime.now().isoformat(),
        'quality_checks': {
            'total_records': quality_checks['total_records'],
            'quality_score': quality_checks['overall_score'],
            'temporal_gaps': quality_checks['temporal_gaps'],
            'outliers': quality_checks['outliers'],
        }
    }
    
    json_path = output_dir / f"{city_name}_report.json"
    with open(json_path, 'w') as f:
        json.dump(json_report, f, indent=2, default=str)
    
    print_success(f"  JSON report: {json_path}")
    
    return aq_path


# =============================================================================
# ERROR HANDLING & FALLBACK
# =============================================================================

def handle_api_failure(city_info, error):
    """Handle API failure with helpful suggestions."""
    print_section("API Error", "❌")
    print_error(f"Failed to fetch data: {error}")
    
    print("\n  💡 Suggestions:")
    print("     1. Check your internet connection")
    print("     2. The OpenAQ API might be temporarily unavailable")
    print("     3. Try a different city with better data availability:")
    
    alt_cities = [c for c in AVAILABLE_CITIES.values() if c['name'] != city_info['name']][:3]
    for city in alt_cities:
        print(f"        • {city['name']} ({city['country']})")
    
    print("\n  📦 Fallback Options:")
    print("     1. Use cached sample data (if available)")
    print("     2. Generate mock data for testing")
    
    choice = input("\n  Enter option (1=cached, 2=mock, Enter=exit): ").strip()
    
    if choice == '1':
        return 'cached'
    elif choice == '2':
        return 'mock'
    return 'exit'


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AeroGuard Master Data Acquisition Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--city', type=str, help='City name (e.g., Delhi)')
    parser.add_argument('--days', type=int, default=180, help='Number of days (default: 180 = 6 months)')
    parser.add_argument('--output', type=str, default='data/raw', help='Output directory')
    parser.add_argument('--no-viz', action='store_true', help='Skip visualization generation')
    parser.add_argument('--no-weather', action='store_true', help='Skip weather data')
    parser.add_argument('--quiet', action='store_true', help='Minimal output')
    
    args = parser.parse_args()
    
    print_banner()
    
    # City selection
    if args.city:
        # Find city in predefined list or create custom
        city_info = None
        for info in AVAILABLE_CITIES.values():
            if info['name'].lower() == args.city.lower():
                city_info = info
                break
        
        if not city_info:
            city_info = {
                'name': args.city,
                'country': 'Custom',
                'lat': None,
                'lon': None,
                'recommended': False,
                'note': 'Custom city'
            }
    else:
        city_info = select_city_interactive()
    
    # Days selection
    if not args.city:  # Interactive mode
        days = select_days_interactive()
    else:
        days = args.days
    
    # Confirm settings
    print_section("Download Settings", "⚙️")
    print(f"  🌍 City: {city_info['name']} ({city_info['country']})")
    print(f"  📅 Days: {days}")
    print(f"  🌤️  Include Weather: {'No' if args.no_weather else 'Yes'}")
    print(f"  📊 Generate Visualizations: {'No' if args.no_viz else 'Yes'}")
    print(f"  📁 Output: {args.output}")
    
    if not args.city:
        confirm = input("\n  Proceed with download? (Y/n): ").strip().lower()
        if confirm == 'n':
            print_warning("Cancelled by user.")
            return
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "plots").mkdir(exist_ok=True)
    
    # Initialize loaders
    print_section("Initializing Data Loaders", "🔧")
    loader = OpenAQDataLoader(cache_dir="cache")
    weather_fetcher = WeatherDataFetcher() if not args.no_weather else None
    print_success("Data loaders initialized")
    
    # Fetch data
    print_section(f"Fetching Data for {city_info['name']}", "📡")
    print_info("This may take several minutes depending on data availability...")
    
    try:
        df = loader.fetch_city_measurements(
            city=city_info['name'],
            parameter='pm25',
            days=days,
            include_weather=not args.no_weather,
            show_progress=True
        )
        
        if df.empty:
            fallback = handle_api_failure(city_info, "No data returned")
            if fallback == 'mock':
                print_info("Generating mock data...")
                df = loader._generate_mock_measurements(city_info['name'], 'pm25', days)
            elif fallback == 'exit':
                return
        
        print_success(f"Retrieved {len(df):,} records")
        
    except Exception as e:
        fallback = handle_api_failure(city_info, str(e))
        if fallback == 'mock':
            print_info("Generating mock data...")
            df = loader._generate_mock_measurements(city_info['name'], 'pm25', days)
        elif fallback == 'exit':
            return
    
    # Quality checks
    quality_checks = perform_quality_checks(df, city_info['name'])
    
    # Generate visualizations
    if not args.no_viz:
        generate_visualizations(df, city_info['name'], output_dir)
    
    # Save outputs
    aq_path = save_outputs(df, city_info, quality_checks, output_dir, loader)
    
    # Final summary
    print_section("Data Acquisition Complete", "✅")
    
    if RICH_AVAILABLE:
        summary_table = Table(show_header=False, box=None)
        summary_table.add_column(style="cyan")
        summary_table.add_column(style="white")
        
        summary_table.add_row("📁 Data File:", str(aq_path))
        summary_table.add_row("📊 Total Records:", f"{len(df):,}")
        summary_table.add_row("🏆 Quality Score:", f"{quality_checks['overall_score']}/100")
        summary_table.add_row("📅 Date Range:", f"{quality_checks['date_range']['days_covered']} days")
        
        console.print(Panel(summary_table, title="Summary", border_style="green"))
    else:
        print(f"  📁 Data File: {aq_path}")
        print(f"  📊 Total Records: {len(df):,}")
        print(f"  🏆 Quality Score: {quality_checks['overall_score']}/100")
        print(f"  📅 Date Range: {quality_checks['date_range']['days_covered']} days")
    
    print("\n  🚀 Next Steps:")
    print("     1. Run the preprocessing pipeline: python run_pipeline.py")
    print("     2. Launch the dashboard: streamlit run app.py")
    print("     3. View visualizations in: data/raw/plots/")
    print()


if __name__ == "__main__":
    main()
