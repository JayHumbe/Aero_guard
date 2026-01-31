
import argparse
import sys
import argparse
from pathlib import Path
from datetime import datetime
import time
import pandas as pd
import warnings

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data_loader import OpenAQDataLoader
from src.preprocessing import preprocess_pipeline
from src.forecasting import XGBoostForecaster

# Filter warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

def print_header(text):
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)

def print_step(emoji, text):
    print(f"\n{emoji} {text}...")

def print_success(text):
    print(f"  ✅ {text}")

def print_error(text):
    print(f"  ❌ {text}")

def main():
    parser = argparse.ArgumentParser(description="AeroGuard Master Pipeline")
    parser.add_argument('--city', type=str, default='Delhi', help='City to model (default: Delhi)')
    parser.add_argument('--days', type=int, default=30, help='Days of history to fetch (default: 30)')
    parser.add_argument('--quick', action='store_true', help='Skip training if model exists')
    parser.add_argument('--force', action='store_true', help='Force retrain')
    
    args = parser.parse_args()
    
    start_global = datetime.now()
    print_header(f"🚀 AeroGuard Pipeline: {args.city}")
    
    # ---------------------------------------------------------
    # 1. Data Acquisition
    # ---------------------------------------------------------
    print_step("📡", "Checking data availability")
    
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Check for existing recent file
    existing_files = list(data_dir.glob(f"{args.city.lower()}_pm25_*.csv"))
    df = None
    
    if existing_files and not args.force:
        # Use most recent file
        latest_file = max(existing_files, key=lambda f: f.stat().st_mtime)
        print(f"  Found existing data: {latest_file.name}")
        df = pd.read_csv(latest_file)
        print_success(f"Loaded {len(df)} records")
    else:
        # Check if we should fetch
        print("  Fetching fresh data from OpenAQ...")
        loader = OpenAQDataLoader(cache_dir="cache")
        try:
            df = loader.fetch_city_measurements(
                city=args.city,
                parameter='pm25',
                days=args.days,
                include_weather=True,
                show_progress=True
            )
            
            # Save it
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            save_path = data_dir / f"{args.city.lower()}_pm25_{args.days}d_{timestamp}.csv"
            df.to_csv(save_path, index=False)
            print_success(f"Downloaded and saved {len(df)} records to {save_path.name}")
            
        except Exception as e:
            print_error(f"Failed to fetch data: {e}")
            sys.exit(1)

    if df is None or df.empty:
        print_error("No data available to proceed.")
        sys.exit(1)

    # ---------------------------------------------------------
    # 2. Preprocessing
    # ---------------------------------------------------------
    print_step("🧹", "Running preprocessing pipeline")
    
    try:
        processed_df, train_df, test_df, preprocessor = preprocess_pipeline(df, pm25_column='pm25')
        print_success("Preprocessing complete")
        print(f"    - Training samples: {len(train_df)}")
        print(f"    - Testing samples:  {len(test_df)}")
        print(f"    - Features:         {len(preprocessor.get_feature_columns())}")
        
    except Exception as e:
        print_error(f"Preprocessing failed: {e}")
        sys.exit(1)

    # ---------------------------------------------------------
    # 3. Model Training
    # ---------------------------------------------------------
    model_path = Path(f"models/{args.city.lower()}_xgboost.pkl")
    
    should_train = True
    if args.quick and model_path.exists() and not args.force:
        print_step("⏭️", "Skipping training (Quick Mode)")
        try:
            forecaster = XGBoostForecaster.load_model(str(model_path))
            print_success(f"Loaded existing model from {model_path.name}")
            should_train = False
        except Exception:
            print("  ⚠️ Failed to load model, retraining...")
            should_train = True
            
    if should_train:
        print_step("🧠", "Training XGBoost Model")
        try:
            forecaster = XGBoostForecaster()
            metrics = forecaster.train(train_df, train_df['pm25'])
            
            print_success("Training complete")
            print(f"    - RMSE: {metrics['rmse']:.2f}")
            print(f"    - MAE:  {metrics['mae']:.2f}")
            
            # Save model
            forecaster.save_model(str(model_path))
            print(f"  💾 Model saved to models/{model_path.name}")
            
        except Exception as e:
            print_error(f"Training failed: {e}")
            sys.exit(1)

    # ---------------------------------------------------------
    # 4. Evaluation
    # ---------------------------------------------------------
    print_step("⚖️", "Evaluating Performance")
    
    try:
        eval_metrics = forecaster.evaluate(test_df, test_df['pm25'])
        
        print("\n" + "-" * 40)
        print(f"  🎯 FINAL TEST RESULTS")
        print("-" * 40)
        print(f"  RMSE: {eval_metrics['rmse']:.2f} µg/m³")
        print(f"  MAE:  {eval_metrics['mae']:.2f} µg/m³")
        print(f"  MAPE: {eval_metrics['mape']:.1f}%")
        print("-" * 40)
        
        if eval_metrics['rmse'] < 50:
             print("  🌟 STATUS: EXCELLENT PERFORMACE")
        elif eval_metrics['rmse'] < 80:
             print("  ✅ STATUS: GOOD PERFORMANCE")
        else:
             print("  ⚠️ STATUS: NEEDS OPTIMIZATION")
             
    except Exception as e:
        print_error(f"Evaluation failed: {e}")

    # ---------------------------------------------------------
    # 5. Success
    # ---------------------------------------------------------
    total_time = datetime.now() - start_global
    print("\n" + "=" * 60)
    print(f"  ✨ PIPELINE COMPLETED SUCCESSFULLY in {total_time.total_seconds():.1f}s")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    main()
