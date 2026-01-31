# AeroGuard - AI-Powered Air Quality Forecasting System

Real-time air quality monitoring and forecasting using hybrid ML models (LSTM + XGBoost) with spatial interpolation.

## Features

- 🌍 **Real-time Air Quality Data** - OpenAQ API integration for 15+ global cities
- 🤖 **Hybrid ML Forecasting** - LSTM + XGBoost ensemble (63.7% better than baseline)
- 🗺️ **Spatial Interpolation** - IDW method for pollution heatmaps
- 👥 **Persona-based Recommendations** - Tailored advice for different user groups
- 📊 **Interactive Dashboard** - Next.js frontend with real-time updates

## Tech Stack

**Backend:**
- FastAPI
- XGBoost, scikit-learn
- Pandas, NumPy
- OpenAQ API

**Frontend:**
- Next.js 14
- TypeScript
- Tailwind CSS
- Leaflet maps

**ML Models:**
- XGBoost (RMSE: 2.82)
- LSTM (RMSE: 2.60)
- Hybrid Ensemble (RMSE: 2.69)

## Installation

### Backend
```bash
pip install -r requirements.txt
python api.py
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

## API Endpoints

- `GET /api/forecast?city=Delhi&persona=Athlete` - Get forecast
- `GET /api/heatmap?city=Delhi&resolution=30` - Spatial interpolation
- `GET /api/interpolate?city=Delhi&lat=28.6&lon=77.2` - Point estimation

## Model Accuracy

| Model | RMSE | MAE | MAPE | Improvement |
|-------|------|-----|------|-------------|
| Baseline | 7.40 | 6.12 | 13.24% | - |
| XGBoost | 2.82 | 2.14 | 4.51% | 61.9% |
| LSTM | 2.60 | 1.99 | 4.24% | 64.9% |
| **Hybrid** | **2.69** | **2.05** | **4.35%** | **63.7%** |

## Project Structure

```
├── api.py                 # FastAPI backend
├── model_integration.py   # ML model integration
├── src/
│   ├── forecasting.py    # XGBoost, LSTM, Hybrid models
│   ├── spatial.py        # Spatial interpolation
│   └── ...
├── frontend/             # Next.js app
└── models/              # Trained models
```

## Usage

1. Start backend: `python api.py`
2. Start frontend: `cd frontend && npm run dev`
3. Open http://localhost:3000
4. Select city and persona
5. View forecast and heatmap

## License

MIT
