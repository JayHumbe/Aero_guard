"""
AeroGuard Data Acquisition Script
Downloads air quality data from OpenAQ API and generates quality reports.

Usage:
    python get_data.py                     # Interactive mode
    python get_data.py --city Delhi        # Direct city selection
    python get_data.py --city Delhi --days 90 --parameter pm25
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
import json

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data_loader import OpenAQDataLoader

# Available cities with expected data quality
AVAILABLE_CITIES = {
    'Delhi': {'country': 'India', 'expected_quality': 'High', 'recommended': True},
    'Mumbai': {'country': 'India', 'expected_quality': 'High', 'recommended': False},
    'Bangalore': {'country': 'India', 'expected_quality': 'Medium', 'recommended': False},
    'Chennai': {'country': 'India', 'expected_quality': 'Medium', 'recommended': False},
    'Kolkata': {'country': 'India', 'expected_quality': 'High', 'recommended': False},
    'Beijing': {'country': 'China', 'expected_quality': 'High', 'recommended': False},
    'Shanghai': {'country': 'China', 'expected_quality': 'High', 'recommended': False},
    'Los Angeles': {'country': 'USA', 'expected_quality': 'High', 'recommended': False},
    'New York': {'country': 'USA', 'expected_quality': 'High', 'recommended': False},
    'London': {'country': 'UK', 'expected_quality': 'High', 'recommended': False},
}

AVAILABLE_PARAMETERS = ['pm25', 'pm10', 'o3', 'no2', 'so2', 'co']


def print_banner():
    """Print the application banner."""
    print("\n" + "=" * 60)
    print("  🌬️  AeroGuard Data Acquisition Tool")
    print("  Air Quality Data Downloader with OpenAQ API")
    print("=" * 60 + "\n")


def print_cities():
    """Print available cities."""
    print("📍 Available Cities:")
    print("-" * 45)
    for i, (city, info) in enumerate(AVAILABLE_CITIES.items(), 1):
        recommended = " ⭐ RECOMMENDED" if info['recommended'] else ""
        print(f"  {i:2}. {city:15} ({info['country']:8}) - Quality: {info['expected_quality']}{recommended}")
    print()


def select_city_interactive() -> str:
    """Interactive city selection."""
    print_cities()
    
    while True:
        try:
            choice = input("Enter city number or name (default: 1 - Delhi): ").strip()
            
            if not choice:
                return 'Delhi'
            
            # Try as number
            if choice.isdigit():
                idx = int(choice)
                if 1 <= idx <= len(AVAILABLE_CITIES):
                    return list(AVAILABLE_CITIES.keys())[idx - 1]
                print(f"❌ Invalid number. Please enter 1-{len(AVAILABLE_CITIES)}")
                continue
            
            # Try as city name
            for city in AVAILABLE_CITIES.keys():
                if city.lower() == choice.lower():
                    return city
            
            print(f"❌ City '{choice}' not found. Please try again.")
            
        except KeyboardInterrupt:
            print("\n\n⚠️ Cancelled by user.")
            sys.exit(0)


def select_parameter_interactive() -> str:
    """Interactive parameter selection."""
    print("🧪 Available Parameters:")
    print("-" * 30)
    for i, param in enumerate(AVAILABLE_PARAMETERS, 1):
        default = " (default)" if param == 'pm25' else ""
        print(f"  {i}. {param}{default}")
    print()
    
    while True:
        choice = input("Enter parameter number or name (default: pm25): ").strip()
        
        if not choice:
            return 'pm25'
        
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(AVAILABLE_PARAMETERS):
                return AVAILABLE_PARAMETERS[idx - 1]
        
        if choice.lower() in AVAILABLE_PARAMETERS:
            return choice.lower()
        
        print("❌ Invalid parameter. Using pm25.")
        return 'pm25'


def select_days_interactive() -> int:
    """Interactive days selection."""
    print("📅 Time Range:")
    print("  Recommended: 90 days (good balance of data and download time)")
    print("  Note: Longer periods = more data but slower download")
    print()
    
    while True:
        choice = input("Enter number of days (7-365, default: 90): ").strip()
        
        if not choice:
            return 90
        
        try:
            days = int(choice)
            if 7 <= days <= 365:
                return days
            print("❌ Please enter a value between 7 and 365.")
        except ValueError:
            print("❌ Invalid number. Using 90 days.")
            return 90


def generate_quality_report(df, report: dict, output_dir: Path, city: str):
    """Generate and save a detailed quality report."""
    report_path = output_dir / f"{city.lower()}_quality_report.txt"
    
    lines = [
        "=" * 60,
        f"  DATA QUALITY REPORT - {city.upper()}",
        f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 60,
        "",
        "📊 SUMMARY",
        "-" * 40,
        f"  Total Records: {report['total_records']:,}",
        f"  Date Range: {report['date_range']['start']} to {report['date_range']['end']}",
        f"  Temporal Completeness: {report.get('temporal_completeness', 'N/A')}%",
        f"  Unique Locations: {report.get('unique_locations', 'N/A')}",
        "",
        "📋 COLUMNS",
        "-" * 40,
    ]
    
    for col in report['columns']:
        lines.append(f"  • {col}")
    
    lines.extend([
        "",
        "⚠️ MISSING VALUES",
        "-" * 40,
    ])
    
    for col, count in report['missing_values'].items():
        pct = report['missing_percentage'].get(col, 0)
        if count > 0:
            lines.append(f"  {col}: {count:,} ({pct:.1f}%)")
    
    if all(v == 0 for v in report['missing_values'].values()):
        lines.append("  ✅ No missing values!")
    
    lines.extend([
        "",
        "📈 STATISTICS",
        "-" * 40,
    ])
    
    for col, stats in report.get('statistics', {}).items():
        if stats['mean'] is not None:
            lines.append(f"  {col}:")
            lines.append(f"    Min: {stats['min']:.2f}, Max: {stats['max']:.2f}")
            lines.append(f"    Mean: {stats['mean']:.2f}, Std: {stats['std']:.2f}")
    
    if report.get('locations'):
        lines.extend([
            "",
            "📍 LOCATIONS (first 10)",
            "-" * 40,
        ])
        for loc in report['locations'][:10]:
            lines.append(f"  • {loc}")
    
    lines.extend([
        "",
        "=" * 60,
        "  End of Report",
        "=" * 60,
    ])
    
    report_text = "\n".join(lines)
    
    # Print to console
    print("\n" + report_text)
    
    # Save to file
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    # Also save as JSON
    json_path = output_dir / f"{city.lower()}_quality_report.json"
    with open(json_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\n💾 Report saved to: {report_path}")
    print(f"💾 JSON report saved to: {json_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AeroGuard Data Acquisition Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--city', type=str, help='City name (e.g., Delhi)')
    parser.add_argument('--days', type=int, default=90, help='Number of days (default: 90)')
    parser.add_argument('--parameter', type=str, default='pm25', help='Air quality parameter (default: pm25)')
    parser.add_argument('--output', type=str, default='data/raw', help='Output directory')
    parser.add_argument('--no-weather', action='store_true', help='Skip weather data')
    parser.add_argument('--quiet', action='store_true', help='Minimal output')
    
    args = parser.parse_args()
    
    print_banner()
    
    # Determine city
    if args.city:
        city = args.city
        if city not in AVAILABLE_CITIES:
            print(f"⚠️ City '{city}' not in predefined list. Will attempt to fetch anyway.")
    else:
        city = select_city_interactive()
    
    # Determine parameter (interactive if not provided)
    if not args.city:  # Only interactive if in interactive mode
        parameter = select_parameter_interactive()
        days = select_days_interactive()
    else:
        parameter = args.parameter
        days = args.days
    
    # Confirm settings
    print("\n" + "=" * 40)
    print("📋 DOWNLOAD SETTINGS")
    print("=" * 40)
    print(f"  City: {city}")
    print(f"  Parameter: {parameter}")
    print(f"  Days: {days}")
    print(f"  Include Weather: {not args.no_weather}")
    print(f"  Output: {args.output}")
    print("=" * 40 + "\n")
    
    if not args.city:
        confirm = input("Proceed with download? (Y/n): ").strip().lower()
        if confirm == 'n':
            print("❌ Cancelled.")
            return
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize loader
    print("\n🔄 Initializing data loader...")
    loader = OpenAQDataLoader(cache_dir="cache")
    
    # Fetch data
    print(f"\n📡 Fetching {days} days of {parameter} data for {city}...")
    print("   This may take several minutes depending on data availability.\n")
    
    try:
        df = loader.fetch_city_measurements(
            city=city,
            parameter=parameter,
            days=days,
            include_weather=not args.no_weather,
            show_progress=True
        )
        
        if df.empty:
            print("\n❌ No data retrieved. Please check the city name and try again.")
            return
        
        # Save data
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{city.lower()}_{parameter}_{days}d_{timestamp}"
        
        csv_path = output_dir / f"{filename}.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n✅ Data saved to: {csv_path}")
        
        # Also cache for quick access
        loader.cache_data(df, f"{city.lower()}_{parameter}_latest")
        
        # Generate quality report
        print("\n📊 Generating data quality report...")
        report = loader.generate_data_quality_report(df)
        generate_quality_report(df, report, output_dir, city)
        
        # Final summary
        print("\n" + "=" * 60)
        print("  ✅ DATA ACQUISITION COMPLETE")
        print("=" * 60)
        print(f"  📁 Data file: {csv_path}")
        print(f"  📊 Records: {len(df):,}")
        print(f"  📅 Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
        print("=" * 60 + "\n")
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Download interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Tip: If the API is unavailable, the loader will generate mock data.")
        raise


if __name__ == "__main__":
    main()
