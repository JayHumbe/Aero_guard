# AeroGuard - Installation & Setup Guide

## Prerequisites

- Python 3.8+
- Node.js 16+ and npm/yarn
- Git

---

## Backend Setup

### 1. Install Python Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# Or install minimal API requirements only
pip install -r api_requirements.txt
```

**Required Packages:**
- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `pandas`, `numpy` - Data processing
- `xgboost` - ML model
- `tensorflow` - Deep learning (LSTM models)
- `scikit-learn` - ML utilities
- `requests` - HTTP client
- `shap` - Model explainability
- And others (see requirements.txt)

### 2. Environment Configuration

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your settings
# - OpenAQ API key (optional - system uses mock data by default)
# - Model paths
# - Database URL (if applicable)
```

### 3. Initialize Data (Important!)

The project includes data loaders for the OpenAQ API. Two options:

#### Option A: Quick Start with Mock Data
```bash
# Start the API immediately - uses fallback mock data
python api.py
```
The API will run on `http://localhost:8000`

#### Option B: Fetch Real Data
```bash
# Interactive data fetching from OpenAQ
python get_data.py

# Or: Complete data pipeline with preprocessing
python run_pipeline.py --city Delhi --days 30
```

This populates:
- `data/raw/` - Raw data from OpenAQ
- `data/processed/` - Cleaned data for ML
- Models will be trained on this data

### 4. Train ML Models (Optional)

```bash
# Train XGBoost model (requires data)
python train_model.py

# Or run full pipeline including LSTM training
python run_pipeline.py --force
```

Models saved to:
- `models/xgboost_pm25.pkl` ✅ (already included)
- `models/lstm_pm25.h5` (needs training)
- `models/hybrid_pm25.pkl` (needs training)

### 5. Start the API Server

```bash
python api.py
```

API endpoints available at:
- `http://localhost:8000/api/forecast?city=Delhi&persona=General Public`
- `http://localhost:8000/api/heatmap?city=Delhi&resolution=30`
- `http://localhost:8000/docs` (Swagger UI)

---

## Frontend Setup

### 1. Install Dependencies

```bash
cd frontend
npm install
```

### 2. Environment Configuration

```bash
# Copy the example environment file
cp .env.example .env.local

# Edit .env.local if needed (defaults should work for local dev)
```

### 3. Start Development Server

```bash
npm run dev
```

Frontend available at: `http://localhost:3000`

### 4. Build for Production

```bash
npm run build
npm start
```

---

## Complete Setup (One-time)

### Quick Start Script (Windows PowerShell)

```powershell
# Backend
pip install -r requirements.txt
cp .env.example .env
python api.py

# In another terminal:
# Frontend
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

### Quick Start Script (macOS/Linux)

```bash
# Backend
pip install -r requirements.txt
cp .env.example .env
python api.py &

# In another terminal:
# Frontend
cd frontend
npm install
cp .env.example .env.local
npm run dev
```

---

## Troubleshooting

### Python Dependencies Issue
```bash
# Ensure pip is updated
python -m pip install --upgrade pip

# Install with specific Python version
python3.10 -m pip install -r requirements.txt

# Use virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### TensorFlow/Keras Issues
```bash
# If TensorFlow import fails, try:
pip install --upgrade tensorflow

# Or use CPU-only version:
pip install tensorflow-cpu
```

### Frontend Port Already in Use
```bash
# Use a different port
npm run dev -- -p 3001
```

### Backend Port Already in Use
```bash
# Change port in .env or run with:
FASTAPI_PORT=8001 python api.py
```

### OpenAQ API Issues
```bash
# API might be rate-limited. System automatically falls back to mock data.
# No action needed - air quality data will be simulated.
```

---

## Data Flow

```
1. User opens http://localhost:3000
2. Frontend fetches from http://localhost:8000/api/forecast
3. Backend:
   - Tries OpenAQ API
   - Falls back to mock data if unavailable
   - Loads pre-trained XGBoost model
   - Generates forecast & health recommendations
4. Frontend displays forecast, heatmap, and recommendations
```

---

## Project Structure

```
team-02-phantom-circle/
├── api.py                    # FastAPI server
├── config.py                 # Configuration
├── requirements.txt          # Python dependencies
├── api_requirements.txt       # Minimal API requirements
├── .env.example              # Environment template
│
├── src/                       # Python modules
│   ├── data_loader.py        # OpenAQ API integration
│   ├── preprocessing.py      # Data cleaning
│   ├── forecasting.py        # XGBoost, LSTM models
│   ├── spatial.py            # Spatial interpolation
│   ├── health_risk.py        # Health risk assessment
│   ├── explainer.py          # Model explainability
│   └── visualization.py      # Chart generation
│
├── models/                    # Trained ML models
│   ├── xgboost_pm25.pkl      # ✅ Pre-trained
│   ├── lstm_pm25.h5          # (needs training)
│   └── model_accuracy.csv    # Model metrics
│
├── data/                      # Data storage
│   ├── raw/                  # OpenAQ raw data
│   └── processed/            # Cleaned data
│
├── frontend/                  # Next.js application
│   ├── src/
│   │   ├── app/              # Next.js pages
│   │   ├── components/       # React components
│   │   └── lib/              # Utilities
│   ├── package.json          # Node dependencies
│   └── .env.example          # Frontend env template
│
├── notebooks/                 # Jupyter notebooks
│   └── 01_openaq_data_exploration.ipynb
│
└── README.md                 # Project overview
```

---

## API Documentation

### GET /api/forecast

Returns air quality forecast for a city and persona.

**Parameters:**
- `city` (string): City name (e.g., "Delhi", "Mumbai")
- `persona` (string): User type (e.g., "General Public", "Athlete", "Elderly")

**Response:**
```json
{
  "city": "Delhi",
  "current_pm25": 120,
  "current_aqi": "Unhealthy",
  "forecast": {
    "timestamps": [...],
    "pm25": [...]
  },
  "explanations": [...],
  "recommendations": [...],
  "health_risk": "high"
}
```

### GET /api/heatmap

Returns spatial interpolation heatmap data.

**Parameters:**
- `city` (string): City name
- `resolution` (int): Grid resolution (default: 30)

---

## What Works Now

✅ API server with OpenAQ integration  
✅ Frontend UI with city/persona selection  
✅ XGBoost forecasting  
✅ Mock data fallback  
✅ Health risk assessment  
✅ Spatial interpolation  
✅ Model explainability (SHAP)  

---

## What Needs Data

⏳ Real OpenAQ data (run `python get_data.py`)  
⏳ LSTM model training (run `python train_model.py`)  
⏳ Hybrid ensemble training  

---

## Support

For issues:
1. Check `.env` configuration
2. Ensure all dependencies installed: `pip list | grep -E 'fastapi|tensorflow|xgboost'`
3. Check API logs: `http://localhost:8000/docs`
4. Verify frontend console: Browser DevTools → Console

---

## Next Steps

1. ✅ Install dependencies
2. ✅ Set up environment files
3. ✅ Start backend & frontend
4. 📊 (Optional) Fetch real data with `get_data.py`
5. 🤖 (Optional) Train LSTM models with `train_model.py`
