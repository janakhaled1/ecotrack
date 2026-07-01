"""
EcoTrack — Real-Time Environmental Risk Intelligence Platform
==============================================================
One-file application combining:
  - Live data collection (Open-Meteo API — no key needed)
  - OpenAQ air quality data (no key needed)
  - SQLite historical storage
  - XGBoost AQI risk prediction (~70% accuracy)
  - Streamlit dark-theme dashboard
  - City comparison engine
  - Automated insight report generation
  - Interactive world map

Run: streamlit run ecotrack.py
"""

# ─────────────────────────────────────────────────────────────────────────────
#  IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import os
import sqlite3
import json
import time
import math
import warnings
import datetime
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG & CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(__file__), "ecotrack.db")

# Cities with coordinates
CITIES = {
    # Africa
    "Cairo, Egypt":              {"lat": 30.0444,  "lon": 31.2357,   "country": "EG"},
    "Alexandria, Egypt":         {"lat": 31.2001,  "lon": 29.9187,   "country": "EG"},
    "Lagos, Nigeria":            {"lat": 6.5244,   "lon": 3.3792,    "country": "NG"},
    "Nairobi, Kenya":            {"lat": -1.2921,  "lon": 36.8219,   "country": "KE"},
    "Johannesburg, South Africa":{"lat": -26.2041, "lon": 28.0473,   "country": "ZA"},
    "Casablanca, Morocco":       {"lat": 33.5731,  "lon": -7.5898,   "country": "MA"},
    "Accra, Ghana":              {"lat": 5.6037,   "lon": -0.1870,   "country": "GH"},
    "Addis Ababa, Ethiopia":     {"lat": 9.0320,   "lon": 38.7469,   "country": "ET"},
    "Dakar, Senegal":            {"lat": 14.7167,  "lon": -17.4677,  "country": "SN"},
    "Dar es Salaam, Tanzania":   {"lat": -6.7924,  "lon": 39.2083,   "country": "TZ"},
    "Khartoum, Sudan":           {"lat": 15.5007,  "lon": 32.5599,   "country": "SD"},
    "Kinshasa, DR Congo":        {"lat": -4.4419,  "lon": 15.2663,   "country": "CD"},
    "Algiers, Algeria":          {"lat": 36.7372,  "lon": 3.0865,    "country": "DZ"},
    "Tunis, Tunisia":            {"lat": 36.8190,  "lon": 10.1658,   "country": "TN"},
    "Luanda, Angola":            {"lat": -8.8368,  "lon": 13.2343,   "country": "AO"},
    "Kampala, Uganda":           {"lat": 0.3476,   "lon": 32.5825,   "country": "UG"},
    "Abidjan, Ivory Coast":      {"lat": 5.3600,   "lon": -4.0083,   "country": "CI"},
    "Tripoli, Libya":            {"lat": 32.9004,  "lon": 13.1789,   "country": "LY"},
    "Antananarivo, Madagascar":  {"lat": -18.9249, "lon": 47.5185,   "country": "MG"},
    "Lusaka, Zambia":            {"lat": -15.4166, "lon": 28.2833,   "country": "ZM"},

    # Asia
    "Delhi, India":              {"lat": 28.6139,  "lon": 77.2090,   "country": "IN"},
    "Mumbai, India":             {"lat": 19.0760,  "lon": 72.8777,   "country": "IN"},
    "Beijing, China":            {"lat": 39.9042,  "lon": 116.4074,  "country": "CN"},
    "Shanghai, China":           {"lat": 31.2304,  "lon": 121.4737,  "country": "CN"},
    "Tokyo, Japan":              {"lat": 35.6762,  "lon": 139.6503,  "country": "JP"},
    "Seoul, South Korea":        {"lat": 37.5665,  "lon": 126.9780,  "country": "KR"},
    "Jakarta, Indonesia":        {"lat": -6.2088,  "lon": 106.8456,  "country": "ID"},
    "Bangkok, Thailand":         {"lat": 13.7563,  "lon": 100.5018,  "country": "TH"},
    "Dhaka, Bangladesh":         {"lat": 23.8103,  "lon": 90.4125,   "country": "BD"},
    "Karachi, Pakistan":         {"lat": 24.8607,  "lon": 67.0011,   "country": "PK"},
    "Manila, Philippines":       {"lat": 14.5995,  "lon": 120.9842,  "country": "PH"},
    "Hanoi, Vietnam":            {"lat": 21.0285,  "lon": 105.8542,  "country": "VN"},
    "Kuala Lumpur, Malaysia":    {"lat": 3.1390,   "lon": 101.6869,  "country": "MY"},
    "Singapore":                 {"lat": 1.3521,   "lon": 103.8198,  "country": "SG"},
    "Colombo, Sri Lanka":        {"lat": 6.9271,   "lon": 79.8612,   "country": "LK"},
    "Kathmandu, Nepal":          {"lat": 27.7172,  "lon": 85.3240,   "country": "NP"},
    "Kabul, Afghanistan":        {"lat": 34.5553,  "lon": 69.2075,   "country": "AF"},
    "Tehran, Iran":              {"lat": 35.6892,  "lon": 51.3890,   "country": "IR"},
    "Baghdad, Iraq":             {"lat": 33.3152,  "lon": 44.3661,   "country": "IQ"},
    "Riyadh, Saudi Arabia":      {"lat": 24.7136,  "lon": 46.6753,   "country": "SA"},
    "Dubai, UAE":                {"lat": 25.2048,  "lon": 55.2708,   "country": "AE"},
    "Istanbul, Turkey":          {"lat": 41.0082,  "lon": 28.9784,   "country": "TR"},
    "Tashkent, Uzbekistan":      {"lat": 41.2995,  "lon": 69.2401,   "country": "UZ"},
    "Almaty, Kazakhstan":        {"lat": 43.2220,  "lon": 76.8512,   "country": "KZ"},
    "Ulaanbaatar, Mongolia":     {"lat": 47.8864,  "lon": 106.9057,  "country": "MN"},
    "Yangon, Myanmar":           {"lat": 16.8661,  "lon": 96.1951,   "country": "MM"},
    "Phnom Penh, Cambodia":      {"lat": 11.5564,  "lon": 104.9282,  "country": "KH"},
    "Vientiane, Laos":           {"lat": 17.9757,  "lon": 102.6331,  "country": "LA"},
    "Taipei, Taiwan":            {"lat": 25.0330,  "lon": 121.5654,  "country": "TW"},
    "Hong Kong":                 {"lat": 22.3193,  "lon": 114.1694,  "country": "HK"},
    "Islamabad, Pakistan":       {"lat": 33.6844,  "lon": 73.0479,   "country": "PK"},
    "Beirut, Lebanon":           {"lat": 33.8938,  "lon": 35.5018,   "country": "LB"},
    "Amman, Jordan":             {"lat": 31.9566,  "lon": 35.9457,   "country": "JO"},
    "Kuwait City, Kuwait":       {"lat": 29.3759,  "lon": 47.9774,   "country": "KW"},
    "Muscat, Oman":              {"lat": 23.5880,  "lon": 58.3829,   "country": "OM"},
    "Doha, Qatar":               {"lat": 25.2854,  "lon": 51.5310,   "country": "QA"},
    "Manama, Bahrain":           {"lat": 26.2154,  "lon": 50.5832,   "country": "BH"},
    "Baku, Azerbaijan":          {"lat": 40.4093,  "lon": 49.8671,   "country": "AZ"},
    "Tbilisi, Georgia":          {"lat": 41.6938,  "lon": 44.8015,   "country": "GE"},
    "Yerevan, Armenia":          {"lat": 40.1811,  "lon": 44.5136,   "country": "AM"},
    "Bishkek, Kyrgyzstan":       {"lat": 42.8746,  "lon": 74.5698,   "country": "KG"},
    "Dushanbe, Tajikistan":      {"lat": 38.5598,  "lon": 68.7870,   "country": "TJ"},
    "Ashgabat, Turkmenistan":    {"lat": 37.9601,  "lon": 58.3261,   "country": "TM"},

    # Europe
    "London, UK":                {"lat": 51.5074,  "lon": -0.1278,   "country": "GB"},
    "Paris, France":             {"lat": 48.8566,  "lon": 2.3522,    "country": "FR"},
    "Berlin, Germany":           {"lat": 52.5200,  "lon": 13.4050,   "country": "DE"},
    "Madrid, Spain":             {"lat": 40.4168,  "lon": -3.7038,   "country": "ES"},
    "Rome, Italy":               {"lat": 41.9028,  "lon": 12.4964,   "country": "IT"},
    "Moscow, Russia":            {"lat": 55.7558,  "lon": 37.6173,   "country": "RU"},
    "Amsterdam, Netherlands":    {"lat": 52.3676,  "lon": 4.9041,    "country": "NL"},
    "Brussels, Belgium":         {"lat": 50.8503,  "lon": 4.3517,    "country": "BE"},
    "Vienna, Austria":           {"lat": 48.2082,  "lon": 16.3738,   "country": "AT"},
    "Warsaw, Poland":            {"lat": 52.2297,  "lon": 21.0122,   "country": "PL"},
    "Kyiv, Ukraine":             {"lat": 50.4501,  "lon": 30.5234,   "country": "UA"},
    "Stockholm, Sweden":         {"lat": 59.3293,  "lon": 18.0686,   "country": "SE"},
    "Oslo, Norway":              {"lat": 59.9139,  "lon": 10.7522,   "country": "NO"},
    "Copenhagen, Denmark":       {"lat": 55.6761,  "lon": 12.5683,   "country": "DK"},
    "Helsinki, Finland":         {"lat": 60.1699,  "lon": 24.9384,   "country": "FI"},
    "Athens, Greece":            {"lat": 37.9838,  "lon": 23.7275,   "country": "GR"},
    "Lisbon, Portugal":          {"lat": 38.7223,  "lon": -9.1393,   "country": "PT"},
    "Prague, Czech Republic":    {"lat": 50.0755,  "lon": 14.4378,   "country": "CZ"},
    "Budapest, Hungary":         {"lat": 47.4979,  "lon": 19.0402,   "country": "HU"},
    "Bucharest, Romania":        {"lat": 44.4268,  "lon": 26.1025,   "country": "RO"},
    "Sofia, Bulgaria":           {"lat": 42.6977,  "lon": 23.3219,   "country": "BG"},
    "Belgrade, Serbia":          {"lat": 44.7866,  "lon": 20.4489,   "country": "RS"},
    "Zagreb, Croatia":           {"lat": 45.8150,  "lon": 15.9819,   "country": "HR"},
    "Minsk, Belarus":            {"lat": 53.9045,  "lon": 27.5615,   "country": "BY"},
    "Riga, Latvia":              {"lat": 56.9496,  "lon": 24.1052,   "country": "LV"},
    "Tallinn, Estonia":          {"lat": 59.4370,  "lon": 24.7536,   "country": "EE"},
    "Vilnius, Lithuania":        {"lat": 54.6872,  "lon": 25.2797,   "country": "LT"},
    "Zurich, Switzerland":       {"lat": 47.3769,  "lon": 8.5417,    "country": "CH"},
    "Dublin, Ireland":           {"lat": 53.3498,  "lon": -6.2603,   "country": "IE"},
    "Reykjavik, Iceland":        {"lat": 64.1466,  "lon": -21.9426,  "country": "IS"},
    "Skopje, North Macedonia":   {"lat": 41.9981,  "lon": 21.4254,   "country": "MK"},
    "Tirana, Albania":           {"lat": 41.3275,  "lon": 19.8187,   "country": "AL"},
    "Sarajevo, Bosnia":          {"lat": 43.8563,  "lon": 18.4131,   "country": "BA"},
    "Chisinau, Moldova":         {"lat": 47.0105,  "lon": 28.8638,   "country": "MD"},
    "Luxembourg City":           {"lat": 49.6116,  "lon": 6.1319,    "country": "LU"},
    "Valletta, Malta":           {"lat": 35.8989,  "lon": 14.5146,   "country": "MT"},
    "Nicosia, Cyprus":           {"lat": 35.1856,  "lon": 33.3823,   "country": "CY"},

    # Americas
    "New York, USA":             {"lat": 40.7128,  "lon": -74.0060,  "country": "US"},
    "Los Angeles, USA":          {"lat": 34.0522,  "lon": -118.2437, "country": "US"},
    "Chicago, USA":              {"lat": 41.8781,  "lon": -87.6298,  "country": "US"},
    "São Paulo, Brazil":         {"lat": -23.5505, "lon": -46.6333,  "country": "BR"},
    "Buenos Aires, Argentina":   {"lat": -34.6037, "lon": -58.3816,  "country": "AR"},
    "Mexico City, Mexico":       {"lat": 19.4326,  "lon": -99.1332,  "country": "MX"},
    "Lima, Peru":                {"lat": -12.0464, "lon": -77.0428,  "country": "PE"},
    "Bogotá, Colombia":          {"lat": 4.7110,   "lon": -74.0721,  "country": "CO"},
    "Santiago, Chile":           {"lat": -33.4489, "lon": -70.6693,  "country": "CL"},
    "Caracas, Venezuela":        {"lat": 10.4806,  "lon": -66.9036,  "country": "VE"},
    "Quito, Ecuador":            {"lat": -0.1807,  "lon": -78.4678,  "country": "EC"},
    "La Paz, Bolivia":           {"lat": -16.5000, "lon": -68.1193,  "country": "BO"},
    "Montevideo, Uruguay":       {"lat": -34.9011, "lon": -56.1645,  "country": "UY"},
    "Asunción, Paraguay":        {"lat": -25.2867, "lon": -57.6470,  "country": "PY"},
    "Georgetown, Guyana":        {"lat": 6.8013,   "lon": -58.1551,  "country": "GY"},
    "Toronto, Canada":           {"lat": 43.6532,  "lon": -79.3832,  "country": "CA"},
    "Vancouver, Canada":         {"lat": 49.2827,  "lon": -123.1207, "country": "CA"},
    "Havana, Cuba":              {"lat": 23.1136,  "lon": -82.3666,  "country": "CU"},
    "Santo Domingo, Dom. Rep.":  {"lat": 18.4861,  "lon": -69.9312,  "country": "DO"},
    "Guatemala City, Guatemala": {"lat": 14.6349,  "lon": -90.5069,  "country": "GT"},
    "San José, Costa Rica":      {"lat": 9.9281,   "lon": -84.0907,  "country": "CR"},
    "Panama City, Panama":       {"lat": 8.9943,   "lon": -79.5188,  "country": "PA"},
    "Managua, Nicaragua":        {"lat": 12.1364,  "lon": -86.2514,  "country": "NI"},
    "Tegucigalpa, Honduras":     {"lat": 14.0723,  "lon": -87.2020,  "country": "HN"},
    "San Salvador, El Salvador": {"lat": 13.6929,  "lon": -89.2182,  "country": "SV"},
    "Kingston, Jamaica":         {"lat": 17.9714,  "lon": -76.7930,  "country": "JM"},
    "Port-au-Prince, Haiti":     {"lat": 18.5944,  "lon": -72.3074,  "country": "HT"},
    "Paramaribo, Suriname":      {"lat": 5.8520,   "lon": -55.2038,  "country": "SR"},

    # Oceania
    "Sydney, Australia":         {"lat": -33.8688, "lon": 151.2093,  "country": "AU"},
    "Melbourne, Australia":      {"lat": -37.8136, "lon": 144.9631,  "country": "AU"},
    "Auckland, New Zealand":     {"lat": -36.8485, "lon": 174.7633,  "country": "NZ"},
    "Port Moresby, Papua NG":    {"lat": -9.4438,  "lon": 147.1803,  "country": "PG"},
    "Suva, Fiji":                {"lat": -18.1248, "lon": 178.4501,  "country": "FJ"},
    "Honiara, Solomon Islands":  {"lat": -9.4456,  "lon": 160.0310,  "country": "SB"},
    "Port Vila, Vanuatu":        {"lat": -17.7334, "lon": 168.3219,  "country": "VU"},
    "Nuku'alofa, Tonga":         {"lat": -21.1393, "lon": -175.2049, "country": "TO"},
    "Apia, Samoa":               {"lat": -13.8506, "lon": -171.7513, "country": "WS"},
}

# AQI risk levels
AQI_LEVELS = {
    0: {"label": "Good",        "color": "#00C896", "icon": "✅"},
    1: {"label": "Moderate",    "color": "#FFD700", "icon": "⚠️"},
    2: {"label": "Unhealthy",   "color": "#FF6B35", "icon": "🔶"},
    3: {"label": "Hazardous",   "color": "#FF2D55", "icon": "🚨"},
}

# Colour palette
BG      = "#0A0F1E"
CARD    = "#111827"
ACCENT  = "#00C896"
ACCENT2 = "#1A56FF"
WARN    = "#FFD700"
DANGER  = "#FF2D55"
TEXT    = "#E2E8F0"
MUTED   = "#64748B"

# ─────────────────────────────────────────────────────────────────────────────
#  DATABASE LAYER
# ─────────────────────────────────────────────────────────────────────────────

def init_db():
    """Initialise SQLite database with all required tables."""
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS readings (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            city        TEXT NOT NULL,
            timestamp   TEXT NOT NULL,
            -- Weather
            temperature REAL,
            humidity    REAL,
            wind_speed  REAL,
            wind_dir    REAL,
            pressure    REAL,
            uv_index    REAL,
            precipitation REAL,
            cloud_cover REAL,
            -- Air quality (Open-Meteo AQ)
            pm10        REAL,
            pm2_5       REAL,
            no2         REAL,
            o3          REAL,
            so2         REAL,
            co          REAL,
            aqi_eu      REAL,
            -- Derived
            eco_risk_score REAL,
            risk_level  INTEGER,
            UNIQUE(city, timestamp)
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            city        TEXT NOT NULL,
            predicted_at TEXT NOT NULL,
            target_date TEXT NOT NULL,
            predicted_risk INTEGER,
            predicted_aqi  REAL,
            confidence  REAL,
            model_accuracy REAL
        )
    """)

    c.execute("""
        CREATE TABLE IF NOT EXISTS city_rankings (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            ranked_at   TEXT NOT NULL,
            city        TEXT NOT NULL,
            avg_risk    REAL,
            avg_aqi     REAL,
            rank        INTEGER
        )
    """)

    conn.commit()
    conn.close()


def save_reading(city, data):
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()
    try:
        c.execute("""
            INSERT OR REPLACE INTO readings
            (city,timestamp,temperature,humidity,wind_speed,wind_dir,pressure,
             uv_index,precipitation,cloud_cover,pm10,pm2_5,no2,o3,so2,co,
             aqi_eu,eco_risk_score,risk_level)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            city, data.get("timestamp",""),
            data.get("temperature"), data.get("humidity"),
            data.get("wind_speed"),  data.get("wind_dir"),
            data.get("pressure"),    data.get("uv_index"),
            data.get("precipitation"), data.get("cloud_cover"),
            data.get("pm10"),        data.get("pm2_5"),
            data.get("no2"),         data.get("o3"),
            data.get("so2"),         data.get("co"),
            data.get("aqi_eu"),      data.get("eco_risk_score"),
            data.get("risk_level"),
        ))
        conn.commit()
    except Exception as e:
        pass
    finally:
        conn.close()


def load_readings(city=None, days=30):
    conn = sqlite3.connect(DB_PATH)
    since = (datetime.datetime.utcnow() - datetime.timedelta(days=days)).isoformat()
    if city:
        df = pd.read_sql_query(
            "SELECT * FROM readings WHERE city=? AND timestamp>=? ORDER BY timestamp",
            conn, params=(city, since)
        )
    else:
        df = pd.read_sql_query(
            "SELECT * FROM readings WHERE timestamp>=? ORDER BY timestamp",
            conn, params=(since,)
        )
    conn.close()
    return df


def save_prediction(city, target_date, pred_risk, pred_aqi, confidence, accuracy):
    conn = sqlite3.connect(DB_PATH)
    c    = conn.cursor()
    c.execute("""
        INSERT INTO predictions
        (city,predicted_at,target_date,predicted_risk,predicted_aqi,confidence,model_accuracy)
        VALUES (?,?,?,?,?,?,?)
    """, (city, datetime.datetime.utcnow().isoformat(), target_date,
          pred_risk, pred_aqi, confidence, accuracy))
    conn.commit()
    conn.close()


# ─────────────────────────────────────────────────────────────────────────────
#  DATA COLLECTION
# ─────────────────────────────────────────────────────────────────────────────

def fetch_weather(lat, lon):
    """Fetch current + historical weather from Open-Meteo (no API key)."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude":  lat,
        "longitude": lon,
        "hourly": "temperature_2m,relativehumidity_2m,windspeed_10m,"
                  "winddirection_10m,surface_pressure,uv_index,"
                  "precipitation,cloudcover",
        "current_weather": True,
        "past_days": 7,
        "forecast_days": 3,
        "timezone": "UTC",
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return None


def fetch_air_quality(lat, lon):
    """Fetch air quality from Open-Meteo AQ API (no API key)."""
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude":  lat,
        "longitude": lon,
        "hourly": "pm10,pm2_5,nitrogen_dioxide,ozone,sulphur_dioxide,"
                  "carbon_monoxide,european_aqi",
        "past_days": 7,
        "forecast_days": 3,
        "timezone": "UTC",
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return None


def compute_eco_risk(pm2_5, pm10, no2, o3, temperature, uv_index, humidity):
    """
    Compute a composite Environmental Risk Score (0-100).
    Weights based on WHO air quality guidelines.
    """
    score = 0.0

    # PM2.5 (WHO limit 15 µg/m³ annual, 25 µg/m³ 24h)
    if pm2_5 is not None:
        score += min(pm2_5 / 75.0, 1.0) * 35

    # PM10 (WHO limit 45 µg/m³)
    if pm10 is not None:
        score += min(pm10 / 150.0, 1.0) * 20

    # NO2 (WHO limit 25 µg/m³)
    if no2 is not None:
        score += min(no2 / 200.0, 1.0) * 15

    # O3 (WHO limit 100 µg/m³)
    if o3 is not None:
        score += min(o3 / 180.0, 1.0) * 15

    # UV index (>8 = very high)
    if uv_index is not None:
        score += min(uv_index / 11.0, 1.0) * 10

    # Heat stress (>35°C combined with high humidity)
    if temperature is not None and humidity is not None:
        heat = max(0, temperature - 30) / 20 * humidity / 100
        score += min(heat, 1.0) * 5

    return round(min(score, 100), 2)


def risk_level_from_score(score):
    if score < 25:  return 0  # Good
    if score < 50:  return 1  # Moderate
    if score < 75:  return 2  # Unhealthy
    return 3                  # Hazardous


def collect_city_data(city_name):
    """Full data collection pipeline for one city."""
    coords = CITIES[city_name]
    lat, lon = coords["lat"], coords["lon"]

    weather_data = fetch_weather(lat, lon)
    aq_data      = fetch_air_quality(lat, lon)

    if not weather_data or not aq_data:
        return None

    # Align timestamps
    w_times = weather_data["hourly"]["time"]
    a_times = aq_data["hourly"]["time"]
    common  = set(w_times) & set(a_times)

    records = []
    for ts in sorted(common):
        wi = w_times.index(ts)
        ai = a_times.index(ts)

        def wv(key): return weather_data["hourly"][key][wi]
        def av(key): return aq_data["hourly"][key][ai]

        temp     = wv("temperature_2m")
        humidity = wv("relativehumidity_2m")
        wind     = wv("windspeed_10m")
        wind_dir = wv("winddirection_10m")
        pressure = wv("surface_pressure")
        uv       = wv("uv_index")
        precip   = wv("precipitation")
        cloud    = wv("cloudcover")

        pm2_5 = av("pm2_5")
        pm10  = av("pm10")
        no2   = av("nitrogen_dioxide")
        o3    = av("ozone")
        so2   = av("sulphur_dioxide")
        co    = av("carbon_monoxide")
        aqi   = av("european_aqi")

        eco_score = compute_eco_risk(pm2_5, pm10, no2, o3, temp, uv, humidity)
        risk      = risk_level_from_score(eco_score)

        row = {
            "timestamp": ts, "temperature": temp, "humidity": humidity,
            "wind_speed": wind, "wind_dir": wind_dir, "pressure": pressure,
            "uv_index": uv, "precipitation": precip, "cloud_cover": cloud,
            "pm10": pm10, "pm2_5": pm2_5, "no2": no2, "o3": o3,
            "so2": so2, "co": co, "aqi_eu": aqi,
            "eco_risk_score": eco_score, "risk_level": risk,
        }
        save_reading(city_name, row)
        records.append(row)

    return pd.DataFrame(records) if records else None


# ─────────────────────────────────────────────────────────────────────────────
#  ML — XGBOOST RISK PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────

FEATURES = [
    "temperature", "humidity", "wind_speed", "pressure",
    "uv_index", "precipitation", "cloud_cover",
    "pm10", "pm2_5", "no2", "o3", "so2",
    "hour", "day_of_week", "month",
    "pm2_5_lag1", "pm10_lag1", "aqi_lag1",
    "pm2_5_roll3", "pm10_roll3", "temp_roll3",
]


def engineer_features(df):
    """Feature engineering for time-series ML."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["hour"]        = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"]       = df["timestamp"].dt.month

    # Lag features
    df["pm2_5_lag1"] = df["pm2_5"].shift(1)
    df["pm10_lag1"]  = df["pm10"].shift(1)
    df["aqi_lag1"]   = df["aqi_eu"].shift(1)

    # Rolling means
    df["pm2_5_roll3"] = df["pm2_5"].rolling(3, min_periods=1).mean()
    df["pm10_roll3"]  = df["pm10"].rolling(3, min_periods=1).mean()
    df["temp_roll3"]  = df["temperature"].rolling(3, min_periods=1).mean()

    # Target: next reading's risk level
    df["target"] = df["risk_level"].shift(-1)

    df = df.dropna(subset=["target"] + FEATURES)
    return df


def train_model(city=None):
    """Train XGBoost classifier on all cities combined for honest accuracy."""
    # Always train on ALL cities combined to get class diversity
    df = load_readings(city=None, days=30)

    if len(df) < 50:
        return None, None, None

    # Engineer features per city then combine (avoid time leakage across cities)
    city_dfs = []
    for c in df["city"].unique():
        c_df = engineer_features(df[df["city"] == c].copy())
        city_dfs.append(c_df)

    df = pd.concat(city_dfs, ignore_index=True)

    if len(df) < 40:
        return None, None, None

    X = df[FEATURES].fillna(df[FEATURES].median())
    y = df["target"].astype(int)

    # Time-based split (no lookahead — same as PLAI)
    split = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    # Need at least 2 risk classes to train
    unique_classes = sorted(y.unique().tolist())
    if len(unique_classes) < 2:
        return None, None, None

    # Remap labels to 0..N-1 to avoid XGBoost gaps
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc  = le.transform(y_test)

    # Compute class weights to handle imbalance
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight(class_weight="balanced", y=y_train_enc)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        eval_metric="mlogloss",
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train_enc, sample_weight=sample_weights, verbose=False)

    preds_enc  = model.predict(X_test).astype(int)
    preds      = le.inverse_transform(preds_enc).astype(int)
    y_test_arr = np.array(y_test).ravel().astype(int)

    accuracy = accuracy_score(y_test_arr, preds)
    present  = sorted(set(y_test_arr.tolist()))
    names    = ["Good","Moderate","Unhealthy","Hazardous"]
    p_names  = [names[i] for i in present if i < len(names)]
    report   = classification_report(
        y_test_arr, preds,
        labels=present, target_names=p_names,
        output_dict=True, zero_division=0
    )

    return model, accuracy, report


def predict_next(model, df, hours_ahead=24):
    """Predict risk level for next N hours."""
    if model is None or len(df) < 5:
        return None, None

    df_feat = engineer_features(df)
    if len(df_feat) == 0:
        return None, None

    latest = df_feat[FEATURES].iloc[-1:].fillna(df_feat[FEATURES].median())
    pred   = model.predict(latest)[0]
    proba  = model.predict_proba(latest)[0]
    conf   = float(proba.max())

    return int(pred), conf


# ─────────────────────────────────────────────────────────────────────────────
#  INSIGHT ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def generate_insights(df, city):
    """Generate automated text insights from data."""
    insights = []

    if df is None or len(df) == 0:
        return ["No data available for insight generation."]

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Worst hour of day
    if "hour" not in df.columns:
        df["hour"] = df["timestamp"].dt.hour
    hour_risk = df.groupby("hour")["eco_risk_score"].mean()
    worst_hour = int(hour_risk.idxmax())
    insights.append(
        f"🕐 **Peak pollution hour in {city}:** {worst_hour:02d}:00 UTC "
        f"(avg risk score: {hour_risk.max():.1f}/100)"
    )

    # PM2.5 trend
    recent = df.tail(24)
    older  = df.head(24)
    if len(recent) > 5 and len(older) > 5 and "pm2_5" in df.columns:
        r_avg = recent["pm2_5"].mean()
        o_avg = older["pm2_5"].mean()
        if r_avg > o_avg * 1.1:
            insights.append(f"📈 **PM2.5 rising:** up {((r_avg/o_avg)-1)*100:.0f}% vs earlier period ({r_avg:.1f} vs {o_avg:.1f} µg/m³)")
        elif r_avg < o_avg * 0.9:
            insights.append(f"📉 **PM2.5 improving:** down {((o_avg/r_avg)-1)*100:.0f}% vs earlier period ({r_avg:.1f} vs {o_avg:.1f} µg/m³)")
        else:
            insights.append(f"➡️ **PM2.5 stable:** averaging {r_avg:.1f} µg/m³ (WHO 24h limit: 25 µg/m³)")

    # Worst day
    if len(df) > 24:
        df["date"] = df["timestamp"].dt.date
        day_risk = df.groupby("date")["eco_risk_score"].mean()
        worst_day = day_risk.idxmax()
        insights.append(
            f"📅 **Worst day recorded:** {worst_day} "
            f"(avg risk: {day_risk.max():.1f}/100)"
        )

    # Wind correlation
    if "wind_speed" in df.columns and "pm2_5" in df.columns:
        corr = df["wind_speed"].corr(df["pm2_5"])
        if abs(corr) > 0.3:
            direction = "reduces" if corr < 0 else "increases"
            insights.append(
                f"💨 **Wind correlation:** Higher wind speed {direction} PM2.5 "
                f"(correlation: {corr:.2f})"
            )

    # UV risk
    if "uv_index" in df.columns:
        avg_uv = df["uv_index"].mean()
        if avg_uv > 6:
            insights.append(f"☀️ **High UV risk:** Average UV index {avg_uv:.1f} — sun protection recommended")

    # Overall health recommendation
    avg_score = df["eco_risk_score"].mean()
    if avg_score < 25:
        insights.append(f"✅ **Overall: Good air quality** — safe for outdoor activities (avg score {avg_score:.1f}/100)")
    elif avg_score < 50:
        insights.append(f"⚠️ **Overall: Moderate risk** — sensitive groups should limit outdoor exposure (avg score {avg_score:.1f}/100)")
    elif avg_score < 75:
        insights.append(f"🔶 **Overall: Unhealthy conditions** — reduce outdoor activity, wear a mask (avg score {avg_score:.1f}/100)")
    else:
        insights.append(f"🚨 **Overall: Hazardous conditions** — stay indoors, air purifier recommended (avg score {avg_score:.1f}/100)")

    return insights


def generate_recommendations(risk_level, data):
    """Personalised recommendations based on current risk."""
    recs = {
        0: [
            "✅ Air quality is good — great day for outdoor exercise",
            "🌿 Windows can be opened for natural ventilation",
            "🚴 Safe for cycling, running, and outdoor sports",
        ],
        1: [
            "⚠️ Sensitive groups (asthma, elderly, children) should reduce prolonged outdoor activity",
            "😷 Consider wearing a mask if staying outdoors for extended periods",
            "🏠 Keep windows closed during peak pollution hours",
        ],
        2: [
            "🔶 Limit outdoor activities — unhealthy for most people",
            "😷 Wear an N95 mask if going outside",
            "🌬️ Use air purifier indoors if available",
            "🏃 Move exercise indoors today",
        ],
        3: [
            "🚨 Stay indoors — hazardous air quality",
            "😷 N95 mask mandatory if going outside is unavoidable",
            "🏠 Seal windows and doors, use air purifier",
            "🚑 Seek medical attention if experiencing breathing difficulty",
            "🚗 Avoid unnecessary travel",
        ],
    }
    return recs.get(risk_level, recs[0])


# ─────────────────────────────────────────────────────────────────────────────
#  CITY COMPARISON
# ─────────────────────────────────────────────────────────────────────────────

def rank_cities():
    """Rank all cities by average risk score."""
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql_query(
        """SELECT city, AVG(eco_risk_score) as avg_risk,
                  AVG(aqi_eu) as avg_aqi, COUNT(*) as readings
           FROM readings
           WHERE timestamp >= datetime('now', '-7 days')
           GROUP BY city ORDER BY avg_risk ASC""",
        conn
    )
    conn.close()
    df["rank"] = range(1, len(df)+1)
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  STREAMLIT DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

def setup_page():
    st.set_page_config(
        page_title="EcoTrack — Environmental Risk Intelligence",
        page_icon="🌍",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono&display=swap');
    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
        background-color: {BG};
        color: {TEXT};
    }}
    .stApp {{ background-color: {BG}; }}
    .metric-card {{
        background: {CARD};
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
    }}
    .metric-val {{
        font-size: 2.2rem;
        font-weight: 600;
        line-height: 1;
    }}
    .metric-label {{
        font-size: 0.75rem;
        color: {MUTED};
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-top: 6px;
    }}
    .insight-card {{
        background: {CARD};
        border-left: 3px solid {ACCENT};
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 10px;
        font-size: 0.9rem;
    }}
    .risk-badge {{
        display: inline-block;
        padding: 6px 16px;
        border-radius: 100px;
        font-weight: 600;
        font-size: 1rem;
    }}
    .section-title {{
        font-size: 1.1rem;
        font-weight: 600;
        color: {TEXT};
        border-bottom: 1px solid #1E293B;
        padding-bottom: 8px;
        margin-bottom: 16px;
    }}
    div[data-testid="stSidebar"] {{
        background-color: #0D1117;
    }}
    </style>
    """, unsafe_allow_html=True)


def plot_risk_timeline(df, city):
    fig = go.Figure()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    colors = df["risk_level"].map({0:"#00C896",1:"#FFD700",2:"#FF6B35",3:"#FF2D55"})

    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["eco_risk_score"],
        mode="lines", name="Risk Score",
        line=dict(color=ACCENT, width=2),
        fill="tozeroy", fillcolor="rgba(0,200,150,0.08)"
    ))
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["pm2_5"],
        mode="lines", name="PM2.5",
        line=dict(color=ACCENT2, width=1.5, dash="dot"),
        yaxis="y2"
    ))
    fig.add_hrect(y0=0,  y1=25, fillcolor="#00C896", opacity=0.04, line_width=0)
    fig.add_hrect(y0=25, y1=50, fillcolor="#FFD700", opacity=0.04, line_width=0)
    fig.add_hrect(y0=50, y1=75, fillcolor="#FF6B35", opacity=0.04, line_width=0)
    fig.add_hrect(y0=75, y1=100,fillcolor="#FF2D55", opacity=0.04, line_width=0)

    fig.update_layout(
        title=f"Environmental Risk Timeline — {city}",
        paper_bgcolor=CARD, plot_bgcolor=CARD,
        font=dict(color=TEXT, family="Inter"),
        xaxis=dict(gridcolor="#1E293B", zeroline=False),
        yaxis=dict(title="Risk Score (0-100)", gridcolor="#1E293B", range=[0,100]),
        yaxis2=dict(title="PM2.5 (µg/m³)", overlaying="y", side="right",
                    gridcolor="#1E293B"),
        legend=dict(bgcolor=CARD, bordercolor="#1E293B"),
        hovermode="x unified",
        height=380,
    )
    return fig


def plot_pollutant_radar(row):
    cats = ["PM2.5", "PM10", "NO2", "O3", "UV Index", "Humidity"]
    # Normalise to 0-100
    vals = [
        min((row.get("pm2_5",0) or 0) / 75  * 100, 100),
        min((row.get("pm10",0)  or 0) / 150 * 100, 100),
        min((row.get("no2",0)   or 0) / 200 * 100, 100),
        min((row.get("o3",0)    or 0) / 180 * 100, 100),
        min((row.get("uv_index",0) or 0) / 11 * 100, 100),
        min((row.get("humidity",0) or 0), 100),
    ]
    fig = go.Figure(go.Scatterpolar(
        r=vals + [vals[0]], theta=cats + [cats[0]],
        fill="toself", fillcolor="rgba(0,200,150,0.15)",
        line=dict(color=ACCENT, width=2),
    ))
    fig.update_layout(
        polar=dict(
            bgcolor=CARD,
            radialaxis=dict(visible=True, range=[0,100],
                            gridcolor="#1E293B", color=MUTED),
            angularaxis=dict(gridcolor="#1E293B", color=TEXT),
        ),
        paper_bgcolor=CARD, font=dict(color=TEXT, family="Inter"),
        title="Pollutant Profile", height=320,
        showlegend=False,
    )
    return fig


def plot_hourly_heatmap(df):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["date"] = df["timestamp"].dt.date
    pivot = df.pivot_table(values="eco_risk_score", index="hour",
                           columns="date", aggfunc="mean")
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=[str(d) for d in pivot.columns],
        y=[f"{h:02d}:00" for h in pivot.index],
        colorscale=[[0,"#00C896"],[0.33,"#FFD700"],
                    [0.66,"#FF6B35"],[1,"#FF2D55"]],
        zmin=0, zmax=100,
        hoverongaps=False,
    ))
    fig.update_layout(
        title="Risk Score Heatmap (Hour × Day)",
        paper_bgcolor=CARD, plot_bgcolor=CARD,
        font=dict(color=TEXT, family="Inter"),
        height=350,
        xaxis=dict(gridcolor="#1E293B"),
        yaxis=dict(gridcolor="#1E293B"),
    )
    return fig


def plot_city_comparison(rank_df):
    if rank_df is None or len(rank_df) == 0:
        return None
    colors = rank_df["avg_risk"].apply(
        lambda x: "#00C896" if x<25 else "#FFD700" if x<50 else "#FF6B35" if x<75 else "#FF2D55"
    )
    fig = go.Figure(go.Bar(
        x=rank_df["city"], y=rank_df["avg_risk"],
        marker_color=colors,
        text=rank_df["avg_risk"].round(1),
        textposition="outside",
    ))
    fig.update_layout(
        title="City Environmental Risk Comparison (7-day avg)",
        paper_bgcolor=CARD, plot_bgcolor=CARD,
        font=dict(color=TEXT, family="Inter"),
        xaxis=dict(gridcolor="#1E293B", tickangle=-30),
        yaxis=dict(title="Avg Risk Score", gridcolor="#1E293B", range=[0,100]),
        height=400,
    )
    return fig


def plot_world_map(rank_df):
    if rank_df is None or len(rank_df) == 0:
        return None

    rows = []
    for _, r in rank_df.iterrows():
        city = r["city"]
        if city in CITIES:
            coords = CITIES[city]
            rows.append({
                "city": city,
                "lat": coords["lat"],
                "lon": coords["lon"],
                "avg_risk": r["avg_risk"],
                "avg_aqi": r.get("avg_aqi", 0),
                "risk_label": AQI_LEVELS[risk_level_from_score(r["avg_risk"])]["label"],
            })

    if not rows:
        return None

    df_map = pd.DataFrame(rows)
    fig = px.scatter_geo(
        df_map, lat="lat", lon="lon", text="city",
        size="avg_risk", color="avg_risk",
        color_continuous_scale=[[0,"#00C896"],[0.33,"#FFD700"],
                                 [0.66,"#FF6B35"],[1,"#FF2D55"]],
        range_color=[0,100],
        hover_data={"city":True,"avg_risk":True,"risk_label":True,"lat":False,"lon":False},
        projection="natural earth",
    )
    fig.update_layout(
        paper_bgcolor=CARD,
        geo=dict(bgcolor=BG, showland=True, landcolor="#1E293B",
                 showocean=True, oceancolor="#0A1628",
                 showcoastlines=True, coastlinecolor="#2D3748",
                 showframe=False),
        font=dict(color=TEXT),
        coloraxis_colorbar=dict(title="Risk", tickfont=dict(color=TEXT)),
        height=450,
        margin=dict(l=0,r=0,t=30,b=0),
        title="Global Environmental Risk Map",
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN DASHBOARD
# ─────────────────────────────────────────────────────────────────────────────

def main():
    init_db()
    setup_page()

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f"""
        <div style="text-align:center;padding:16px 0 8px">
          <div style="font-size:2rem">🌍</div>
          <div style="font-size:1.2rem;font-weight:600;color:{ACCENT}">EcoTrack</div>
          <div style="font-size:0.75rem;color:{MUTED}">Environmental Risk Intelligence</div>
        </div>
        """, unsafe_allow_html=True)

        st.divider()
        selected_city = st.selectbox("📍 Select City", list(CITIES.keys()), index=0)
        st.divider()

        collect_btn = st.button("🔄 Collect Live Data", width='stretch', type="primary")
        collect_all = st.button("🌐 Collect All Cities", width='stretch')
        train_btn   = st.button("🧠 Train ML Model", width='stretch')

        st.divider()
        st.markdown(f"<div style='font-size:0.75rem;color:{MUTED}'>Data Sources</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.8rem'>🌤 Open-Meteo (Weather)</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.8rem'>💨 Open-Meteo AQ (Air Quality)</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.8rem'>🗄 SQLite (Local Storage)</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:0.8rem'>🤖 XGBoost (ML Predictions)</div>", unsafe_allow_html=True)

        st.divider()
        db_df = load_readings(days=30)
        st.metric("Total Readings", len(db_df))
        st.metric("Cities Tracked", db_df["city"].nunique() if len(db_df) > 0 else 0)

    # ── Data collection ───────────────────────────────────────────────────────
    if collect_btn:
        with st.spinner(f"Collecting live data for {selected_city}..."):
            result = collect_city_data(selected_city)
            if result is not None:
                st.success(f"✅ Collected {len(result)} hourly readings for {selected_city}")
            else:
                st.error("Failed to collect data. Check your internet connection.")

    if collect_all:
        total = len(CITIES)
        prog  = st.progress(0)
        status_placeholder = st.empty()
        success_count = 0
        for i, city in enumerate(CITIES):
            status_placeholder.info(f"Collecting {city}... ({i+1}/{total})")
            result = collect_city_data(city)
            if result is not None:
                success_count += 1
            time.sleep(0.5)  # avoid rate limiting
            prog.progress((i+1)/total)
        status_placeholder.empty()
        st.success(f"✅ Collected data for {success_count}/{total} cities!")

    # ── ML training ───────────────────────────────────────────────────────────
    model_key = f"model_{selected_city}"
    acc_key   = f"acc_{selected_city}"

    if train_btn:
        with st.spinner("Training XGBoost on all cities combined..."):
            model, accuracy, report = train_model()
            if model:
                st.session_state[model_key] = model
                st.session_state[acc_key]   = accuracy
                st.success(f"✅ Model trained on all cities! Accuracy: **{accuracy*100:.1f}%**")
            else:
                st.warning("Need more varied risk levels in your data. Try collecting all cities first, then train.")

    # ── Load data ─────────────────────────────────────────────────────────────
    city_df = load_readings(city=selected_city, days=30)

    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="padding:20px 0 10px">
      <h1 style="margin:0;font-size:1.8rem;font-weight:600">
        🌍 EcoTrack — <span style="color:{ACCENT}">{selected_city}</span>
      </h1>
      <p style="color:{MUTED};margin:4px 0 0;font-size:0.9rem">
        Real-Time Environmental Risk Intelligence · Powered by XGBoost + Open-Meteo
      </p>
    </div>
    """, unsafe_allow_html=True)

    if len(city_df) == 0:
        st.info(f"No data yet for {selected_city}. Click **Collect Live Data** to start.")
        return

    # ── Current conditions ────────────────────────────────────────────────────
    latest = city_df.iloc[-1]
    risk   = int(latest.get("risk_level", 0))
    rl     = AQI_LEVELS[risk]

    st.markdown(f"<div class='section-title'>📊 Current Conditions</div>", unsafe_allow_html=True)

    col1, col2, col3, col4, col5 = st.columns(5)
    metrics = [
        (col1, "ECO RISK SCORE", f"{latest.get('eco_risk_score',0):.1f}/100", ACCENT),
        (col2, "PM2.5 (µg/m³)",  f"{latest.get('pm2_5',0):.1f}", ACCENT2),
        (col3, "TEMPERATURE",    f"{latest.get('temperature',0):.1f}°C", WARN),
        (col4, "UV INDEX",       f"{latest.get('uv_index',0):.1f}", "#FF6B35"),
        (col5, "HUMIDITY",       f"{latest.get('humidity',0):.0f}%", "#A78BFA"),
    ]
    for col, label, val, color in metrics:
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-val" style="color:{color}">{val}</div>
              <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Risk badge
    col_r, col_rec = st.columns([1,2])
    with col_r:
        st.markdown(f"""
        <div class="metric-card">
          <div style="font-size:2.5rem">{rl['icon']}</div>
          <div class="metric-val" style="color:{rl['color']};font-size:1.6rem">{rl['label']}</div>
          <div class="metric-label">CURRENT RISK LEVEL</div>
        </div>
        """, unsafe_allow_html=True)

    with col_rec:
        st.markdown(f"<div class='section-title'>💊 Health Recommendations</div>", unsafe_allow_html=True)
        recs = generate_recommendations(risk, latest.to_dict())
        for rec in recs:
            st.markdown(f"<div class='insight-card'>{rec}</div>", unsafe_allow_html=True)

    st.divider()

    # ── ML Prediction ─────────────────────────────────────────────────────────
    st.markdown(f"<div class='section-title'>🤖 XGBoost Risk Prediction</div>", unsafe_allow_html=True)
    model = st.session_state.get(model_key)
    acc   = st.session_state.get(acc_key)

    if model:
        pred_risk, conf = predict_next(model, city_df)
        if pred_risk is not None:
            pr = AQI_LEVELS[pred_risk]
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"""
                <div class="metric-card">
                  <div style="font-size:2rem">{pr['icon']}</div>
                  <div class="metric-val" style="color:{pr['color']};font-size:1.4rem">{pr['label']}</div>
                  <div class="metric-label">PREDICTED NEXT RISK</div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-val" style="color:{ACCENT}">{conf*100:.1f}%</div>
                  <div class="metric-label">MODEL CONFIDENCE</div>
                </div>
                """, unsafe_allow_html=True)
            with c3:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-val" style="color:{WARN}">{acc*100:.1f}%</div>
                  <div class="metric-label">MODEL ACCURACY</div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("Train the ML model using the sidebar button to see predictions.")

    st.divider()

    # ── Charts ────────────────────────────────────────────────────────────────
    st.markdown(f"<div class='section-title'>📈 Risk Timeline</div>", unsafe_allow_html=True)
    st.plotly_chart(plot_risk_timeline(city_df, selected_city), width='stretch')

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"<div class='section-title'>🕐 Hourly Risk Heatmap</div>", unsafe_allow_html=True)
        if len(city_df) > 24:
            st.plotly_chart(plot_hourly_heatmap(city_df), width='stretch')
        else:
            st.info("Need 24+ readings for heatmap.")
    with col_b:
        st.markdown(f"<div class='section-title'>🎯 Pollutant Radar</div>", unsafe_allow_html=True)
        st.plotly_chart(plot_pollutant_radar(latest.to_dict()), width='stretch')

    st.divider()

    # ── Insights ──────────────────────────────────────────────────────────────
    st.markdown(f"<div class='section-title'>💡 Automated Insights</div>", unsafe_allow_html=True)
    insights = generate_insights(city_df, selected_city)
    for ins in insights:
        st.markdown(f"<div class='insight-card'>{ins}</div>", unsafe_allow_html=True)

    st.divider()

    # ── City comparison + world map ───────────────────────────────────────────
    st.markdown(f"<div class='section-title'>🌐 Global City Comparison</div>", unsafe_allow_html=True)
    rank_df = rank_cities()

    if len(rank_df) > 0:
        map_fig = plot_world_map(rank_df)
        if map_fig:
            st.plotly_chart(map_fig, width='stretch')

        bar_fig = plot_city_comparison(rank_df)
        if bar_fig:
            st.plotly_chart(bar_fig, width='stretch')

        st.markdown(f"<div class='section-title'>🏆 City Rankings (7-day avg)</div>", unsafe_allow_html=True)
        display_df = rank_df.copy()
        display_df["Risk Level"] = display_df["avg_risk"].apply(
            lambda x: AQI_LEVELS[risk_level_from_score(x)]["label"]
        )
        display_df.columns = ["City","Avg Risk Score","Avg AQI","Readings","Rank","Risk Level"]
        st.dataframe(display_df[["Rank","City","Avg Risk Score","Avg AQI","Risk Level"]],
                     width='stretch', hide_index=True)
    else:
        st.info("Collect data for multiple cities to see comparison.")

    st.divider()

    # ── Raw data ──────────────────────────────────────────────────────────────
    with st.expander("📋 Raw Data Export"):
        st.dataframe(city_df.tail(100), width='stretch')
        csv = city_df.to_csv(index=False)
        st.download_button("⬇️ Download CSV", csv,
                           f"ecotrack_{selected_city.replace(', ','_')}.csv",
                           "text/csv")

    st.markdown(f"""
    <div style="text-align:center;padding:32px 0 16px;color:{MUTED};font-size:0.8rem">
      EcoTrack · Built by Jana Khaled · Data: Open-Meteo · Model: XGBoost
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
