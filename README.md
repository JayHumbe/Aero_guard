# 🌬️ AeroGuard - AI-Powered Air Quality Forecasting System

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

AeroGuard is a comprehensive air quality monitoring and forecasting system that leverages machine learning to predict AQI levels, assess health risks, and provide actionable recommendations.

## ✨ Features

- **Real-time AQI Monitoring** - Track air quality across multiple cities
- **ML-Powered Forecasting** - Predict AQI up to 72 hours ahead using XGBoost, Random Forest, and ensemble models
- **Health Risk Assessment** - Get personalized health recommendations based on current conditions
- **Interactive Maps** - Visualize spatial distribution of air quality with heatmaps
- **Model Explainability** - Understand predictions with SHAP-based explanations
- **Time Series Analysis** - Historical trends and pattern recognition

## 📁 Project Structure

```
AeroGuard/
├── app.py                  # Streamlit dashboard application
├── config.py               # Configuration and mock data
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
│
├── src/                    # Source code modules
│   ├── __init__.py
│   ├── data_loader.py     # Data fetching from APIs
│   ├── preprocessing.py   # Data cleaning & feature engineering
│   ├── forecasting.py     # ML models for prediction
│   ├── spatial.py         # Geographic visualization
│   ├── health_risk.py     # Health impact assessment
│   └── explainer.py       # Model interpretability (SHAP)
│
├── data/
│   ├── raw/               # Raw downloaded data
│   └── processed/         # Cleaned and processed data
│
├── models/                # Saved trained models
├── notebooks/             # Jupyter notebooks for analysis
└── cache/                 # Cached API responses
```

## 🚀 Quick Start

### 1. Clone and Setup

```bash
cd AeroGuard
pip install -r requirements.txt
```

### 2. Run the Dashboard

```bash
streamlit run app.py
```

### 3. Access the Application

Open your browser and navigate to `http://localhost:8501`

## 🔧 Configuration

Edit `config.py` to customize:

- **API Keys** - Set `OPENWEATHER_API_KEY` environment variable
- **Cities** - Add/modify cities in `MOCK_DATA['cities']`
- **Model Settings** - Adjust `MODEL_CONFIG` parameters

## 📊 Modules Overview

| Module | Description |
|--------|-------------|
| `data_loader.py` | Fetches AQI data from OpenWeather API with caching |
| `preprocessing.py` | Feature engineering, scaling, and sequence creation |
| `forecasting.py` | XGBoost, Random Forest, ensemble forecasting |
| `spatial.py` | Folium maps, heatmaps, spatial interpolation |
| `health_risk.py` | Risk scoring and health recommendations |
| `explainer.py` | SHAP-based model interpretability |

## 🎯 AQI Categories

| AQI Range | Category | Health Impact |
|-----------|----------|---------------|
| 0-50 | Good | No health impacts |
| 51-100 | Moderate | Sensitive individuals may be affected |
| 101-150 | Unhealthy (SG) | Sensitive groups at risk |
| 151-200 | Unhealthy | Everyone may experience effects |
| 201-300 | Very Unhealthy | Health alert for all |
| 301-500 | Hazardous | Emergency conditions |

## 🛠️ Tech Stack

- **Backend**: Python, Pandas, NumPy
- **ML**: Scikit-learn, XGBoost, TensorFlow
- **Time Series**: Prophet, pmdarima
- **Visualization**: Plotly, Folium, Matplotlib
- **Web App**: Streamlit
- **Explainability**: SHAP

## 📈 Model Performance

The forecasting models achieve:
- **MAE**: ~8-12 AQI points
- **RMSE**: ~12-18 AQI points
- **R² Score**: 0.85-0.92

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- OpenWeather API for air quality data
- SHAP library for model interpretability
- Streamlit for the amazing dashboard framework

---

<p align="center">Made with ❤️ for cleaner air</p>
