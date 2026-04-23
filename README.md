# ⚡ EnergyGuard v2 — Smart Energy Anomaly Detection

ML-powered smart energy consumption anomaly detection system with an interactive dashboard.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python) ![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn) ![Chart.js](https://img.shields.io/badge/Chart.js-4.4-blue?logo=chartdotjs)

## Features

- 🧠 **5 ML Algorithms** — Isolation Forest, LOF, Autoencoder (PCA), Rolling Z-Score, Ensemble
- 📊 **Interactive Dashboard** — Energy timeline, hourly profile, severity donut, score histogram
- 🗺️ **Weekly Heatmap** — Hour × day consumption intensity visualization
- 💰 **Cost Estimator** — Adjustable ₹/kWh rate with normal vs anomaly cost breakdown
- 🤖 **AI Recommendations** — Actionable insights based on detected patterns
- 🎯 **Health Score** — 0–100 energy health gauge
- 📤 **File Upload** — CSV/JSON with auto-detection of delimiters, headers, and encodings
- 📡 **Live Feed** — Real-time simulation with rolling detection
- 📥 **CSV Export** — Download anomaly reports

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, FastAPI, Uvicorn |
| ML | scikit-learn (Isolation Forest, LOF, PCA) |
| Data | pandas, NumPy |
| Frontend | HTML5, CSS3, JavaScript, Chart.js |

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/energy-anomaly.git
cd energy-anomaly
pip install -r requirements.txt
python main.py
# Open http://localhost:8000
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/generate` | GET | Generate synthetic energy data |
| `/api/detect` | POST | Run ML anomaly detection |
| `/api/patterns` | POST | Hourly averages + heatmap data |
| `/api/cost` | POST | Cost estimation breakdown |
| `/api/recommendations` | POST | AI-generated insights |
| `/api/upload` | POST | Upload CSV/JSON for analysis |

## Deploy

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

Set the following on Render:
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`

## License

MIT
