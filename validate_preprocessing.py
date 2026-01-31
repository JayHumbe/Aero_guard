"""
AeroGuard Preprocessing Validation Script
==========================================
Validates preprocessing pipeline and generates presentation-ready reports.

Features:
- Before/after comparison of data transformations
- Comprehensive visualizations
- Statistical validation tests
- HTML report generation
- Feature metadata export

Usage:
    python validate_preprocessing.py                    # Use latest data
    python validate_preprocessing.py --city Delhi       # Specify city
    python validate_preprocessing.py --input data.csv   # Use specific file
"""

import argparse
import sys
import json
import pickle
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Try importing optional libraries
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    VIF_AVAILABLE = True
except ImportError:
    VIF_AVAILABLE = False

from src.data_loader import OpenAQDataLoader
from src.preprocessing import AirQualityPreprocessor, preprocess_pipeline

# =============================================================================
# CONFIGURATION
# =============================================================================

COLORS = {
    'primary': '#3498db',
    'success': '#27ae60',
    'warning': '#f39c12',
    'danger': '#e74c3c',
    'info': '#17a2b8'
}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def print_header(text):
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def print_step(emoji, text):
    print(f"\n{emoji} {text}...")


def print_success(text):
    print(f"  ✅ {text}")


def print_warning(text):
    print(f"  ⚠️  {text}")


def print_info(text):
    print(f"  ℹ️  {text}")


def get_memory_usage(df):
    """Get DataFrame memory usage in MB."""
    return df.memory_usage(deep=True).sum() / 1024**2


# =============================================================================
# COMPARISON ANALYSIS
# =============================================================================

def generate_comparison(raw_df, processed_df, train_df, test_df, preprocessor):
    """Generate comprehensive before/after comparison."""
    print_step("📊", "Generating before/after comparison")
    
    comparison = {
        'timestamp': datetime.now().isoformat(),
        'shape': {
            'before': {'rows': len(raw_df), 'cols': len(raw_df.columns)},
            'after': {'rows': len(processed_df), 'cols': len(processed_df.columns)},
            'train': {'rows': len(train_df), 'cols': len(train_df.columns)},
            'test': {'rows': len(test_df), 'cols': len(test_df.columns)}
        },
        'missing_values': {
            'before': {},
            'after': {}
        },
        'memory_mb': {
            'before': round(get_memory_usage(raw_df), 2),
            'after': round(get_memory_usage(processed_df), 2)
        },
        'date_range': {
            'before': {'start': None, 'end': None},
            'after': {'start': None, 'end': None}
        },
        'features': {
            'original': list(raw_df.columns),
            'engineered': preprocessor.get_feature_columns() if hasattr(preprocessor, 'get_feature_columns') else [],
            'new_features': []
        }
    }
    
    # Missing values comparison
    for col in raw_df.columns:
        pct = (raw_df[col].isna().sum() / len(raw_df)) * 100
        comparison['missing_values']['before'][col] = round(pct, 2)
    
    for col in processed_df.columns:
        pct = (processed_df[col].isna().sum() / len(processed_df)) * 100
        comparison['missing_values']['after'][col] = round(pct, 2)
    
    # Date range
    if 'timestamp' in raw_df.columns:
        raw_df['timestamp'] = pd.to_datetime(raw_df['timestamp'])
        comparison['date_range']['before'] = {
            'start': str(raw_df['timestamp'].min()),
            'end': str(raw_df['timestamp'].max())
        }
    
    if 'timestamp' in processed_df.columns:
        processed_df['timestamp'] = pd.to_datetime(processed_df['timestamp'])
        comparison['date_range']['after'] = {
            'start': str(processed_df['timestamp'].min()),
            'end': str(processed_df['timestamp'].max())
        }
    
    # New engineered features
    original_cols = set(raw_df.columns)
    processed_cols = set(processed_df.columns)
    comparison['features']['new_features'] = list(processed_cols - original_cols)
    
    # Print summary
    print(f"\n  📋 Shape: ({comparison['shape']['before']['rows']:,}, {comparison['shape']['before']['cols']}) → "
          f"({comparison['shape']['after']['rows']:,}, {comparison['shape']['after']['cols']})")
    print(f"  📋 Train/Test Split: {len(train_df):,} / {len(test_df):,}")
    print(f"  💾 Memory: {comparison['memory_mb']['before']:.2f} MB → {comparison['memory_mb']['after']:.2f} MB")
    print(f"  🔧 New Features: {len(comparison['features']['new_features'])}")
    
    if comparison['features']['new_features']:
        print("     New features: " + ", ".join(comparison['features']['new_features'][:10]))
        if len(comparison['features']['new_features']) > 10:
            print(f"     ... and {len(comparison['features']['new_features']) - 10} more")
    
    return comparison


# =============================================================================
# VISUALIZATIONS
# =============================================================================

def create_visualizations(raw_df, processed_df, output_dir):
    """Create all validation visualizations."""
    print_step("📈", "Creating visualizations")
    
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)
    
    # Find PM2.5 column
    pm25_col = 'pm25' if 'pm25' in processed_df.columns else 'value'
    
    # Ensure timestamp is datetime
    if 'timestamp' in raw_df.columns:
        raw_df['timestamp'] = pd.to_datetime(raw_df['timestamp'])
    if 'timestamp' in processed_df.columns:
        processed_df['timestamp'] = pd.to_datetime(processed_df['timestamp'])
    
    viz_paths = {}
    
    # 1. Side-by-side time series
    print("  Creating time series comparison...")
    try:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        
        # Raw data
        if 'timestamp' in raw_df.columns and pm25_col in raw_df.columns:
            raw_resampled = raw_df.set_index('timestamp')[pm25_col].resample('D').mean()
            axes[0].plot(raw_resampled.index, raw_resampled.values, color=COLORS['primary'], alpha=0.8)
            axes[0].set_title('Raw Data (Daily Average)', fontweight='bold')
            axes[0].set_ylabel('PM2.5 (µg/m³)')
            axes[0].grid(True, alpha=0.3)
        
        # Processed data
        if 'timestamp' in processed_df.columns and pm25_col in processed_df.columns:
            proc_resampled = processed_df.set_index('timestamp')[pm25_col].resample('D').mean()
            axes[1].plot(proc_resampled.index, proc_resampled.values, color=COLORS['success'], alpha=0.8)
            axes[1].set_title('Processed Data (Daily Average)', fontweight='bold')
            axes[1].set_ylabel('PM2.5 (µg/m³)')
            axes[1].set_xlabel('Date')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        path = viz_dir / 'timeseries_comparison.png'
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        viz_paths['timeseries'] = str(path)
        print_success("Time series comparison saved")
    except Exception as e:
        print_warning(f"Time series plot failed: {e}")
    
    # 2. Missing data heatmap
    print("  Creating missing data heatmap...")
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Before
        missing_before = raw_df.isnull().sum() / len(raw_df) * 100
        missing_before = missing_before[missing_before > 0].head(15)
        if len(missing_before) > 0:
            axes[0].barh(range(len(missing_before)), missing_before.values, color=COLORS['danger'])
            axes[0].set_yticks(range(len(missing_before)))
            axes[0].set_yticklabels(missing_before.index)
            axes[0].set_xlabel('Missing %')
            axes[0].set_title('Before Preprocessing', fontweight='bold')
        else:
            axes[0].text(0.5, 0.5, 'No Missing Values', ha='center', va='center', fontsize=14)
            axes[0].set_title('Before Preprocessing', fontweight='bold')
        
        # After
        missing_after = processed_df.isnull().sum() / len(processed_df) * 100
        missing_after = missing_after[missing_after > 0].head(15)
        if len(missing_after) > 0:
            axes[1].barh(range(len(missing_after)), missing_after.values, color=COLORS['success'])
            axes[1].set_yticks(range(len(missing_after)))
            axes[1].set_yticklabels(missing_after.index)
            axes[1].set_xlabel('Missing %')
            axes[1].set_title('After Preprocessing', fontweight='bold')
        else:
            axes[1].text(0.5, 0.5, 'No Missing Values ✓', ha='center', va='center', fontsize=14, color='green')
            axes[1].set_title('After Preprocessing', fontweight='bold')
        
        plt.tight_layout()
        path = viz_dir / 'missing_data_comparison.png'
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        viz_paths['missing'] = str(path)
        print_success("Missing data heatmap saved")
    except Exception as e:
        print_warning(f"Missing data plot failed: {e}")
    
    # 3. Feature correlation heatmap
    print("  Creating feature correlation heatmap...")
    try:
        feature_cols = [c for c in processed_df.columns if c not in ['timestamp', 'location', 'location_id', 'city']]
        numeric_cols = processed_df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) > 1:
            corr = processed_df[numeric_cols].corr()
            
            plt.figure(figsize=(12, 10))
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
                       center=0, square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
            plt.title('Feature Correlation Matrix', fontweight='bold', fontsize=14)
            plt.tight_layout()
            path = viz_dir / 'feature_correlation.png'
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            viz_paths['correlation'] = str(path)
            print_success("Correlation heatmap saved")
    except Exception as e:
        print_warning(f"Correlation plot failed: {e}")
    
    # 4. Distribution comparison
    print("  Creating distribution comparison...")
    try:
        if pm25_col in raw_df.columns and pm25_col in processed_df.columns:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            axes[0].hist(raw_df[pm25_col].dropna(), bins=50, color=COLORS['primary'], alpha=0.7, edgecolor='white')
            axes[0].axvline(raw_df[pm25_col].mean(), color='red', linestyle='--', label=f'Mean: {raw_df[pm25_col].mean():.1f}')
            axes[0].set_xlabel('PM2.5 (µg/m³)')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Raw Data Distribution', fontweight='bold')
            axes[0].legend()
            
            axes[1].hist(processed_df[pm25_col].dropna(), bins=50, color=COLORS['success'], alpha=0.7, edgecolor='white')
            axes[1].axvline(processed_df[pm25_col].mean(), color='red', linestyle='--', label=f'Mean: {processed_df[pm25_col].mean():.1f}')
            axes[1].set_xlabel('PM2.5 (µg/m³)')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Processed Data Distribution', fontweight='bold')
            axes[1].legend()
            
            plt.tight_layout()
            path = viz_dir / 'distribution_comparison.png'
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            viz_paths['distribution'] = str(path)
            print_success("Distribution comparison saved")
    except Exception as e:
        print_warning(f"Distribution plot failed: {e}")
    
    # 5. Lag feature correlation
    print("  Creating lag feature analysis...")
    try:
        lag_cols = [c for c in processed_df.columns if 'lag' in c.lower()]
        if lag_cols and pm25_col in processed_df.columns:
            correlations = []
            for col in lag_cols:
                corr = processed_df[pm25_col].corr(processed_df[col])
                correlations.append({'feature': col, 'correlation': corr})
            
            corr_df = pd.DataFrame(correlations).sort_values('correlation', ascending=True)
            
            plt.figure(figsize=(10, 6))
            colors = [COLORS['success'] if c > 0 else COLORS['danger'] for c in corr_df['correlation']]
            plt.barh(corr_df['feature'], corr_df['correlation'], color=colors)
            plt.xlabel('Correlation with PM2.5')
            plt.title('Lag Feature Correlations', fontweight='bold')
            plt.axvline(0, color='black', linewidth=0.5)
            plt.tight_layout()
            path = viz_dir / 'lag_correlations.png'
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            viz_paths['lag_corr'] = str(path)
            print_success("Lag correlation plot saved")
    except Exception as e:
        print_warning(f"Lag correlation plot failed: {e}")
    
    # 6. Outlier detection
    print("  Creating outlier detection visualization...")
    try:
        if pm25_col in processed_df.columns:
            Q1 = processed_df[pm25_col].quantile(0.25)
            Q3 = processed_df[pm25_col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            
            fig, ax = plt.subplots(figsize=(12, 5))
            
            normal = processed_df[(processed_df[pm25_col] >= lower) & (processed_df[pm25_col] <= upper)]
            outliers = processed_df[(processed_df[pm25_col] < lower) | (processed_df[pm25_col] > upper)]
            
            if 'timestamp' in processed_df.columns:
                ax.scatter(normal['timestamp'], normal[pm25_col], alpha=0.5, s=10, c=COLORS['primary'], label='Normal')
                ax.scatter(outliers['timestamp'], outliers[pm25_col], alpha=0.8, s=20, c=COLORS['danger'], label='Outliers')
            else:
                ax.scatter(range(len(normal)), normal[pm25_col], alpha=0.5, s=10, c=COLORS['primary'], label='Normal')
            
            ax.axhline(upper, color=COLORS['warning'], linestyle='--', label=f'Upper bound: {upper:.1f}')
            ax.axhline(lower, color=COLORS['warning'], linestyle='--', label=f'Lower bound: {lower:.1f}')
            ax.set_ylabel('PM2.5 (µg/m³)')
            ax.set_title(f'Outlier Detection (IQR Method) - {len(outliers)} outliers found', fontweight='bold')
            ax.legend()
            plt.tight_layout()
            path = viz_dir / 'outlier_detection.png'
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            viz_paths['outliers'] = str(path)
            print_success("Outlier detection plot saved")
    except Exception as e:
        print_warning(f"Outlier plot failed: {e}")
    
    return viz_paths


# =============================================================================
# STATISTICAL TESTS
# =============================================================================

def run_statistical_tests(processed_df, train_df, test_df):
    """Run statistical validation tests."""
    print_step("🧪", "Running statistical validation tests")
    
    tests = {
        'passed': [],
        'failed': [],
        'warnings': []
    }
    
    # 1. Temporal feature validation
    print("  Checking temporal features...")
    if 'hour' in processed_df.columns:
        hour_range = processed_df['hour'].dropna()
        if hour_range.min() >= 0 and hour_range.max() <= 23:
            tests['passed'].append("Hour values in valid range (0-23)")
        else:
            tests['failed'].append(f"Hour values out of range: {hour_range.min()}-{hour_range.max()}")
    
    if 'day_of_week' in processed_df.columns:
        dow_range = processed_df['day_of_week'].dropna()
        if dow_range.min() >= 0 and dow_range.max() <= 6:
            tests['passed'].append("Day of week values in valid range (0-6)")
        else:
            tests['failed'].append(f"Day of week values out of range: {dow_range.min()}-{dow_range.max()}")
    
    # 2. Lag feature verification
    print("  Verifying lag features...")
    pm25_col = 'pm25' if 'pm25' in processed_df.columns else 'value'
    
    for lag_col in [c for c in processed_df.columns if 'lag' in c.lower()]:
        try:
            # Check that lag values are different from current values
            same_pct = (processed_df[pm25_col] == processed_df[lag_col]).mean() * 100
            if same_pct < 50:  # Less than 50% same means lag is working
                tests['passed'].append(f"{lag_col}: correctly shifted ({same_pct:.1f}% identical)")
            else:
                tests['warnings'].append(f"{lag_col}: {same_pct:.1f}% identical to target")
        except:
            pass
    
    # 3. Data leakage check
    print("  Checking for data leakage...")
    if 'timestamp' in train_df.columns and 'timestamp' in test_df.columns:
        train_max = pd.to_datetime(train_df['timestamp']).max()
        test_min = pd.to_datetime(test_df['timestamp']).min()
        
        if train_max < test_min:
            tests['passed'].append(f"No temporal leakage: train ends {train_max.date()}, test starts {test_min.date()}")
        else:
            tests['failed'].append(f"LEAKAGE DETECTED: train max ({train_max}) >= test min ({test_min})")
    
    # 4. Multicollinearity check (VIF)
    print("  Checking multicollinearity (VIF)...")
    if VIF_AVAILABLE:
        try:
            numeric_cols = processed_df.select_dtypes(include=[np.number]).columns.tolist()
            numeric_cols = [c for c in numeric_cols if c not in ['timestamp']][:10]  # Limit for speed
            
            if len(numeric_cols) > 1:
                X = processed_df[numeric_cols].dropna()
                if len(X) > 100:
                    X = X.sample(min(1000, len(X)))  # Sample for speed
                
                vif_data = []
                for i, col in enumerate(numeric_cols):
                    try:
                        vif = variance_inflation_factor(X.values, i)
                        vif_data.append({'feature': col, 'VIF': vif})
                    except:
                        pass
                
                high_vif = [v for v in vif_data if v['VIF'] > 10]
                if high_vif:
                    tests['warnings'].append(f"High VIF (>10) features: {[v['feature'] for v in high_vif]}")
                else:
                    tests['passed'].append("No severe multicollinearity detected (all VIF < 10)")
        except Exception as e:
            tests['warnings'].append(f"VIF calculation failed: {e}")
    else:
        tests['warnings'].append("VIF check skipped (statsmodels not installed)")
    
    # Print results
    print(f"\n  ✅ Passed: {len(tests['passed'])}")
    for t in tests['passed']:
        print(f"     • {t}")
    
    if tests['warnings']:
        print(f"\n  ⚠️  Warnings: {len(tests['warnings'])}")
        for t in tests['warnings']:
            print(f"     • {t}")
    
    if tests['failed']:
        print(f"\n  ❌ Failed: {len(tests['failed'])}")
        for t in tests['failed']:
            print(f"     • {t}")
    
    return tests


# =============================================================================
# HTML REPORT GENERATION
# =============================================================================

def generate_html_report(comparison, tests, viz_paths, output_dir, city):
    """Generate presentation-ready HTML report."""
    print_step("📄", "Generating HTML report")
    
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AeroGuard Preprocessing Report - {city}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Segoe UI', Tahoma, sans-serif; background: #f5f7fa; color: #2c3e50; line-height: 1.6; }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 40px; border-radius: 10px; margin-bottom: 30px; text-align: center; }}
        .header h1 {{ font-size: 2.5em; margin-bottom: 10px; }}
        .header p {{ opacity: 0.9; }}
        .card {{ background: white; border-radius: 10px; padding: 25px; margin-bottom: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        .card h2 {{ color: #667eea; border-bottom: 2px solid #667eea; padding-bottom: 10px; margin-bottom: 20px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; }}
        .stat-box {{ background: #f8f9fa; padding: 20px; border-radius: 8px; text-align: center; }}
        .stat-box .value {{ font-size: 2em; font-weight: bold; color: #667eea; }}
        .stat-box .label {{ color: #6c757d; font-size: 0.9em; }}
        .arrow {{ color: #27ae60; font-weight: bold; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #eee; }}
        th {{ background: #f8f9fa; font-weight: 600; }}
        .pass {{ color: #27ae60; }} .fail {{ color: #e74c3c; }} .warn {{ color: #f39c12; }}
        .viz-img {{ width: 100%; max-width: 100%; border-radius: 8px; margin: 10px 0; }}
        .feature-list {{ columns: 2; column-gap: 20px; }}
        .feature-list li {{ margin-bottom: 8px; }}
        .badge {{ display: inline-block; padding: 4px 10px; border-radius: 20px; font-size: 0.85em; margin: 2px; }}
        .badge-pass {{ background: #d4edda; color: #155724; }}
        .badge-fail {{ background: #f8d7da; color: #721c24; }}
        .badge-warn {{ background: #fff3cd; color: #856404; }}
        .recommendations {{ background: #e8f4fd; padding: 20px; border-radius: 8px; border-left: 4px solid #3498db; }}
        .footer {{ text-align: center; padding: 30px; color: #6c757d; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🌍 AeroGuard Preprocessing Report</h1>
            <p>{city} Air Quality Data | Generated: {comparison['timestamp'][:19]}</p>
        </div>
        
        <div class="card">
            <h2>📊 Data Transformation Summary</h2>
            <div class="grid">
                <div class="stat-box">
                    <div class="value">{comparison['shape']['before']['rows']:,} <span class="arrow">→</span> {comparison['shape']['after']['rows']:,}</div>
                    <div class="label">Rows (Before → After)</div>
                </div>
                <div class="stat-box">
                    <div class="value">{comparison['shape']['before']['cols']} <span class="arrow">→</span> {comparison['shape']['after']['cols']}</div>
                    <div class="label">Columns (Before → After)</div>
                </div>
                <div class="stat-box">
                    <div class="value">{comparison['memory_mb']['before']:.1f} <span class="arrow">→</span> {comparison['memory_mb']['after']:.1f}</div>
                    <div class="label">Memory (MB)</div>
                </div>
                <div class="stat-box">
                    <div class="value">{len(comparison['features']['new_features'])}</div>
                    <div class="label">New Engineered Features</div>
                </div>
            </div>
            
            <h3 style="margin-top: 25px;">📅 Date Range</h3>
            <p><strong>Before:</strong> {comparison['date_range']['before']['start'][:10] if comparison['date_range']['before']['start'] else 'N/A'} to {comparison['date_range']['before']['end'][:10] if comparison['date_range']['before']['end'] else 'N/A'}</p>
            <p><strong>After:</strong> {comparison['date_range']['after']['start'][:10] if comparison['date_range']['after']['start'] else 'N/A'} to {comparison['date_range']['after']['end'][:10] if comparison['date_range']['after']['end'] else 'N/A'}</p>
            
            <h3 style="margin-top: 25px;">🔧 Engineered Features</h3>
            <ul class="feature-list">
                {''.join(f'<li>{f}</li>' for f in comparison['features']['new_features'][:20])}
            </ul>
        </div>
        
        <div class="card">
            <h2>🧪 Validation Tests</h2>
            <p><span class="badge badge-pass">✅ {len(tests['passed'])} Passed</span>
               <span class="badge badge-warn">⚠️ {len(tests['warnings'])} Warnings</span>
               <span class="badge badge-fail">❌ {len(tests['failed'])} Failed</span></p>
            
            <table>
                <tr><th>Status</th><th>Test Result</th></tr>
                {''.join(f'<tr><td class="pass">✅</td><td>{t}</td></tr>' for t in tests['passed'])}
                {''.join(f'<tr><td class="warn">⚠️</td><td>{t}</td></tr>' for t in tests['warnings'])}
                {''.join(f'<tr><td class="fail">❌</td><td>{t}</td></tr>' for t in tests['failed'])}
            </table>
        </div>
        
        <div class="card">
            <h2>📈 Visualizations</h2>
            {''.join(f'<img src="visualizations/{Path(p).name}" class="viz-img" alt="{k}">' for k, p in viz_paths.items())}
        </div>
        
        <div class="card">
            <h2>💡 Recommendations</h2>
            <div class="recommendations">
                <h4>For Feature Selection:</h4>
                <ul>
                    <li>Use lag features (pm25_lag_1h, pm25_lag_3h, pm25_lag_6h) - high correlation with target</li>
                    <li>Include temporal features (hour, day_of_week, is_weekend, is_rush_hour)</li>
                    <li>Add weather features if available (wind_speed, humidity, temperature)</li>
                    <li>Consider dropping features with VIF > 10 to reduce multicollinearity</li>
                </ul>
                <h4 style="margin-top: 15px;">For Modeling:</h4>
                <ul>
                    <li>Train/test split is temporal - no data leakage detected</li>
                    <li>Consider using rolling window validation for time series</li>
                    <li>Use RMSE and MAE as primary metrics</li>
                </ul>
            </div>
        </div>
        
        <div class="footer">
            <p>🌍 AeroGuard - AI Air Quality Forecasting System</p>
            <p>Report generated for academic/competition purposes</p>
        </div>
    </div>
</body>
</html>"""
    
    report_path = output_dir / 'preprocessing_report.html'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print_success(f"HTML report saved: {report_path}")
    return report_path


# =============================================================================
# SAVE OUTPUTS
# =============================================================================

def save_outputs(processed_df, preprocessor, comparison, output_dir, city):
    """Save processed data and metadata."""
    print_step("💾", "Saving outputs")
    
    city_lower = city.lower().replace(' ', '_')
    
    # 1. Processed CSV
    csv_path = output_dir / f'{city_lower}_processed.csv'
    processed_df.to_csv(csv_path, index=False)
    print_success(f"Processed data: {csv_path}")
    
    # 2. Feature metadata
    feature_cols = preprocessor.get_feature_columns() if hasattr(preprocessor, 'get_feature_columns') else []
    
    metadata = {
        'city': city,
        'generated_at': comparison['timestamp'],
        'total_records': len(processed_df),
        'features': {
            'count': len(feature_cols),
            'names': feature_cols,
            'types': {col: str(processed_df[col].dtype) for col in feature_cols if col in processed_df.columns}
        },
        'target': 'pm25',
        'preprocessing_stats': preprocessor.get_stats() if hasattr(preprocessor, 'get_stats') else {}
    }
    
    meta_path = output_dir / 'feature_metadata.json'
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    print_success(f"Feature metadata: {meta_path}")
    
    # 3. Save scaler (if using StandardScaler)
    try:
        from sklearn.preprocessing import StandardScaler
        
        numeric_cols = processed_df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [c for c in numeric_cols if c not in ['timestamp', 'location_id']]
        
        scaler = StandardScaler()
        scaler.fit(processed_df[numeric_cols].dropna())
        
        scaler_path = output_dir / 'scaler.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print_success(f"Scaler: {scaler_path}")
    except Exception as e:
        print_warning(f"Scaler save failed: {e}")
    
    return csv_path


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="AeroGuard Preprocessing Validation")
    parser.add_argument('--city', type=str, default='Delhi', help='City name')
    parser.add_argument('--input', type=str, help='Input CSV file path')
    parser.add_argument('--days', type=int, default=90, help='Days to fetch if no input')
    parser.add_argument('--output', type=str, default='data/processed', help='Output directory')
    
    args = parser.parse_args()
    
    print_header("🔍 AeroGuard Preprocessing Validation")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load raw data
    print_step("📥", "Loading raw data")
    
    if args.input and Path(args.input).exists():
        raw_df = pd.read_csv(args.input)
        print_success(f"Loaded from {args.input}: {len(raw_df):,} rows")
    else:
        loader = OpenAQDataLoader(cache_dir="cache")
        raw_df = loader.fetch_city_measurements(
            city=args.city, parameter='pm25', days=args.days, include_weather=True
        )
        print_success(f"Fetched from API: {len(raw_df):,} rows")
    
    # Apply preprocessing
    print_step("⚙️", "Applying preprocessing pipeline")
    
    processed_df, train_df, test_df, preprocessor = preprocess_pipeline(raw_df, pm25_column='pm25')
    print_success(f"Preprocessing complete: {len(processed_df):,} rows")
    
    # Generate comparison
    comparison = generate_comparison(raw_df, processed_df, train_df, test_df, preprocessor)
    
    # Create visualizations
    viz_paths = create_visualizations(raw_df, processed_df, output_dir)
    
    # Run statistical tests
    tests = run_statistical_tests(processed_df, train_df, test_df)
    
    # Generate HTML report
    report_path = generate_html_report(comparison, tests, viz_paths, output_dir, args.city)
    
    # Save outputs
    save_outputs(processed_df, preprocessor, comparison, output_dir, args.city)
    
    # Final summary
    print_header("✅ Validation Complete")
    print(f"  📄 HTML Report: {report_path}")
    print(f"  📁 All outputs in: {output_dir}")
    print(f"  🧪 Tests: {len(tests['passed'])} passed, {len(tests['warnings'])} warnings, {len(tests['failed'])} failed")
    print()


if __name__ == "__main__":
    main()
