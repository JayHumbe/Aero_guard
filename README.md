# 🌍 AeroGuard - AI Air Quality Forecaster

An AI-powered air quality prediction system that forecasts PM2.5 levels up to 6 hours ahead using XGBoost machine learning.

## ✨ Features

- **Real-time Data**: Fetches air quality data from OpenAQ API
- **6-Hour Forecasting**: XGBoost-based PM2.5 predictions with confidence intervals
- **Health Risk Assessment**: EPA/WHO-based health recommendations
- **Interactive Dashboard**: Streamlit-powered visualization with heatmaps
- **Model Explainability**: SHAP-based feature importance analysis

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the ML Pipeline
```bash
# Train model for Delhi (default)
python run_pipeline.py --city Delhi --days 30

# Quick mode (skip training if model exists)
python run_pipeline.py --city Delhi --quick

# Force retrain
python run_pipeline.py --city Delhi --force
```

### 3. Launch Dashboard
```bash
streamlit run app.py
```

## 📁 Project Structure

```
team-02-phantom-circle/
├── app.py                 # Streamlit dashboard
├── config.py              # Configuration & mock data
├── run_pipeline.py        # Master ML pipeline
├── requirements.txt       # Dependencies
├── src/
│   ├── data_loader.py     # OpenAQ API integration
│   ├── preprocessing.py   # Feature engineering
│   ├── forecasting.py     # XGBoost model
│   ├── visualization.py   # Plotly charts
│   ├── health_risk.py     # Health risk classification
│   ├── explainer.py       # SHAP explainability
│   └── spatial.py         # Geographic heatmaps
├── data/
│   ├── raw/               # Raw downloaded data
│   └── processed/         # Processed datasets
├── models/                # Saved model files
└── notebooks/             # Jupyter notebooks
```

## 🏙️ Supported Cities

- Delhi, India
- Beijing, China
- Los Angeles, USA
- London, UK

## 📊 Model Performance

The XGBoost model is evaluated on:
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **MAPE** (Mean Absolute Percentage Error)

## 👥 Team

**Team 02 - Phantom Circle**

## 📄 License

MIT License
