# AeroGuard - Air Quality Monitoring System

## Setup Instructions

### Backend Setup

1. Install Python dependencies:
```bash
pip install -r requirements.txt
pip install -r api_requirements.txt
```

2. Start the FastAPI backend:
```bash
python api.py
```
Backend will run on `http://localhost:8000`

### Frontend Setup

1. Navigate to frontend directory:
```bash
cd frontend
```

2. Install dependencies:
```bash
npm install
```

3. Start the development server:
```bash
npm run dev
```
Frontend will run on `http://localhost:3000`

## Usage

1. Make sure the backend is running first (port 8000)
2. Then start the frontend (port 3000)
3. Open browser to `http://localhost:3000`
4. Select a city and persona to view air quality data

## Features

- Real-time air quality data from OpenAQ
- PM2.5 forecasting
- Persona-based recommendations
- Interactive pollution maps
- Spatial interpolation heatmaps
