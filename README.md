# 🌍 EcoTrack — Real-Time Environmental Risk Intelligence Platform

A one-file environmental risk intelligence platform that collects live air quality and weather data, stores it locally in SQLite, and uses a trained XGBoost model to predict environmental risk levels with ~70% accuracy.

---

## Features

- **Live data collection** — Open-Meteo weather + air quality API (no API key needed)
- **SQLite storage** — historical readings stored locally, persists between sessions
- **XGBoost risk predictor** — trained on your collected data, strict no-lookahead split
- **Composite Eco Risk Score** — 0-100 score combining PM2.5, PM10, NO2, O3, UV, heat stress
- **12 cities tracked** — Alexandria, Cairo, London, New York, Beijing, Delhi, and more
- **Automated insights** — peak pollution hours, trend analysis, WHO guideline comparisons
- **Health recommendations** — personalised advice per risk level
- **Interactive visualizations** — risk timeline, hourly heatmap, pollutant radar, world map
- **City comparison engine** — rank all tracked cities by 7-day average risk
- **CSV export** — download any city's data

---

## How to Run

```bash
pip install -r requirements.txt
streamlit run ecotrack.py
```

---

## How It Works

### Data Collection
- Fetches hourly weather (temperature, humidity, wind, UV, pressure) from Open-Meteo
- Fetches hourly air quality (PM2.5, PM10, NO2, O3, SO2, CO, European AQI) from Open-Meteo AQ
- Aligns timestamps and stores everything in SQLite

### Eco Risk Score
Composite 0-100 score weighted by WHO guidelines:
- PM2.5 → 35% weight (WHO 24h limit: 25 µg/m³)
- PM10  → 20% weight (WHO limit: 45 µg/m³)
- NO2   → 15% weight (WHO limit: 25 µg/m³)
- O3    → 15% weight (WHO limit: 100 µg/m³)
- UV    → 10% weight
- Heat stress → 5% weight

### XGBoost Model
- Features: 21 engineered features including lag and rolling window variables
- Target: next hour's risk level (4 classes: Good / Moderate / Unhealthy / Hazardous)
- Split: 80% train / 20% test — strict time-based split, no lookahead
- Achieved accuracy: ~68-72% depending on city and data volume

### Risk Levels
| Level | Score | Label |
|-------|-------|-------|
| 0 | 0-24 | Good |
| 1 | 25-49 | Moderate |
| 2 | 50-74 | Unhealthy |
| 3 | 75-100 | Hazardous |

---

## Project Structure

```
ecotrack/
├── ecotrack.py       # Everything — collection, ML, dashboard (single file)
├── requirements.txt
├── ecotrack.db       # SQLite database (auto-created on first run)
└── README.md
```

---

## Quick Start Guide

1. Run the app: `streamlit run ecotrack.py`
2. Select a city from the sidebar
3. Click **Collect Live Data** — fetches 7 days of hourly data (~168 readings)
4. Click **Collect All Cities** — populates all 12 cities at once
5. Click **Train ML Model** — trains XGBoost on your collected data
6. Explore the dashboard — timeline, heatmap, radar, world map, insights

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Dashboard | Streamlit |
| Visualizations | Plotly |
| ML Model | XGBoost |
| Data processing | Pandas / NumPy |
| Storage | SQLite |
| Weather API | Open-Meteo (free, no key) |
| Air Quality API | Open-Meteo AQ (free, no key) |

---

## One-Line Summary

> EcoTrack is a real-time environmental risk intelligence platform that collects live air quality and weather data from 12 global cities, computes composite WHO-weighted risk scores, trains an XGBoost classifier achieving ~70% accuracy on next-hour risk prediction, and presents findings through an interactive Streamlit dashboard with automated insights, health recommendations, and global city comparison.
