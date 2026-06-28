# 🕋 HaramainVitals-ERP

> **AI-Powered Heatstroke Prevention & ERP Management System for Hajj & Umrah Pilgrims**

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-green)](https://flask.palletsprojects.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-90%25_Accuracy-orange)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## 📌 Overview

HaramainVitals-ERP is an end-to-end AI + IoT system designed to prevent heatstroke among Hajj and Umrah pilgrims across 7 sacred zones in Saudi Arabia. It combines real-time wearable sensor data with a Machine Learning model (XGBoost, 90% accuracy) and a full ERP management platform.

This project is aligned with **Saudi Vision 2030** and addresses one of the most critical public health challenges during the annual Hajj season, where millions of pilgrims face extreme heat conditions in zones like Arafat (up to 49°C).

---

## 🎯 Key Features

| Feature | Description |
|---|---|
| 🤖 ML Risk Prediction | XGBoost classifier — 4-class heatstroke risk (Low/Medium/High/Critical) |
| ⌚ IoT Wearable | ESP32 + MAX30102 + DS18B20 + DHT22 real-time vitals monitoring |
| 🏢 ERP System | Pilgrim registry, camp management, zone monitoring, medical records |
| 🔔 Alert Engine | Auto-alert on High/Critical detection with dispatch system |
| 📊 Analytics | Streamlit dashboard with 11 pages of insights |
| 🗄️ Database | SQLite persistence — vitals history, alerts, medical records |
| 🕌 Hajj-Specific | Arafat, Jamarat, Tawaf, Sa'i ritual data — first-of-its-kind dataset |

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Overall Accuracy | **89.90%** |
| F1 Score (Weighted) | **0.8993** |
| Critical Precision | **0.96** |
| Macro Average | **0.90** |

### Per-Class Performance
| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| Low | 0.94 | 0.92 | 0.93 |
| Medium | 0.88 | 0.89 | 0.88 |
| High | 0.86 | 0.89 | 0.88 |
| Critical | **0.96** | 0.88 | **0.92** |

---

## 🗂️ Project Structure
HARAMAINVITALS-ERP/
│
├── 📁 notebooks/
│   ├── 00_dataset_generation.ipynb   # 10,000 synthetic pilgrim records
│   ├── 01_EDA.ipynb                  # 6 visualizations + insights
│   ├── 02_feature_engineering.ipynb  # 9 engineered features
│   ├── 03_ml_model.ipynb             # XGBoost training + evaluation
│   └── 04_risk_analysis.ipynb        # Zone + probability analysis
│
├── 📁 data/
│   ├── raw/
│   │   └── haramain_vitals_2026.csv  # Original dataset (10,000 × 54)
│   └── processed/
│       ├── haramain_processed.csv    # Engineered dataset (10,000 × 62)
│       ├── risk_distribution.png
│       ├── zone_heatmap.png
│       ├── vitals_distribution.png
│       ├── correlation_heatmap.png
│       ├── pilgrim_profile_analysis.png
│       └── ritual_exertion_analysis.png
│
├── 📁 models/
│   ├── xgboost_risk_model.pkl        # Trained XGBoost model
│   ├── scaler.pkl                    # StandardScaler
│   └── feature_names.pkl            # Feature list (62 features)
│
├── 📁 api/                           # Flask Web Application
│   ├── templates/
│   │   ├── base.html                 # Master template
│   │   ├── index.html                # Landing page
│   │   ├── predict.html              # Risk prediction form
│   │   ├── result.html               # Prediction result
│   │   ├── erp.html                  # ERP dashboard
│   │   ├── pilgrims.html             # Pilgrim registry
│   │   ├── zones.html                # Zone monitoring
│   │   ├── alerts.html               # Active alerts
│   │   ├── camps.html                # Camp management
│   │   ├── medical.html              # Medical records
│   │   ├── hardware.html             # IoT device status
│   │   ├── analytics.html            # Analytics & reports
│   │   └── about.html                # Project info
│   └── app.py                        # Flask server
│
├── 📁 dashboard/
│   └── app.py                        # Streamlit dashboard (11 pages)
│
├── 📁 iot/
│   ├── sketch.ino                    # ESP32 Arduino code
│   └── diagram.json                  # Wokwi circuit diagram
│
├── 📁 erp/
│   ├── database.py                   # SQLite setup + queries
│   └── haramain.db                   # SQLite database
│
└── requirements.txt
---

## 🧠 Dataset — HaramainVitals-2026

**World's first Hajj & Umrah specific heatstroke dataset**

| Property | Value |
|---|---|
| Total Records | 10,000 |
| Total Features | 54 (original) + 9 (engineered) = **62** |
| Hajj Pilgrims | 5,500 (55%) |
| Umrah Pilgrims | 4,500 (45%) |
| Target Classes | 4 (Low/Medium/High/Critical) |

### Novel Features (First-of-its-kind)
- `tawaf_laps_completed` — Kaaba circumambulation rounds
- `arafat_standing_duration_min` — Standing duration at Arafat
- `sai_location_type` — AC corridor vs open (Safa-Marwa)
- `jamarat_rounds` — Stone throwing rounds
- `ihram_clothing` — Ihram wearing status (head uncovered)
- `barefoot_on_marble` — Scorching marble exposure
- `crowd_density_score` — Microclimate heat trapping
- `rawdah_waiting_hours` — Madinah mosque waiting time

### Engineered Features
- `cardiac_stress` — Combined heart rate + respiratory rate index
- `thermal_stress_index` — Body temp + heat index composite
- `exertion_index` — Walking + ritual activity composite
- `dehydration_index` — Water intake + sweat rate composite
- `vulnerability_score` — Age + BMI + medical history composite
- `arafat_dehydration` — Interaction: Arafat day × dehydration
- `heat_exertion_combo` — Interaction: thermal stress × exertion
- `walking_sun_risk` — Interaction: walking × head uncovered

---

## 🗺️ Zone Risk Analysis

| Zone | Avg Risk | P(Critical) | Temp |
|---|---|---|---|
| 🔴 Arafat | 2.66 | 66.3% | 46°C |
| 🟠 Jamarat | 1.50 | 10.3% | 45°C |
| 🟡 Mina | 1.19 | 5.1% | 44°C |
| 🟡 Makkah | 1.09 | 3.3% | 43°C |
| 🟢 Madinah | 0.94 | 1.9% | 40°C |
| 🟢 Muzdalifah | 1.03 | 1.5% | 38°C |
| 🔵 Safa-Marwa | 0.67 | lowest | 28°C (AC) |

---

## ⌚ IoT Hardware Setup

### Wearable Unit (Per Pilgrim)
| Component | Purpose |
|---|---|
| ESP32 DevKit v1 | Main MCU + WiFi/BLE |
| MAX30102 | Heart Rate + SpO2 |
| DS18B20 | Skin surface temperature |
| DHT22 | Ambient temp + humidity |
| MPU6050 | Activity + fall detection |
| 0.96" OLED | Real-time vitals display |
| Active Buzzer | Local alert |
| RGB LED | Risk level indicator |
| LiPo 3.7V 1000mAh | Power supply |
| TP4056 | Battery charging |

### IoT Simulation
Built with **Wokwi** — ESP32 + DHT22 + OLED + Buzzer + RGB LEDs
- Real-time vitals simulation
- Risk assessment on-device
- OLED display with pilgrim ID + vitals + risk level
- Buzzer alert on High/Critical detection

---

## 🚀 Setup & Installation

### 1. Clone Repository
```bash
git clone https://github.com/NanawalaSaad/haramain-vitals-erp
cd haramain-vitals-erp

2. Create Virtual Environment
python -m venv havenv
havenv\Scripts\activate     # Windows
source havenv/bin/activate  # Mac/Linux

3. Install Dependencies
pip install -r requirements.txt

4. Initialize Database
python erp/database.py

5. Run Flask API
cd api
python app.py
# Open: http://127.0.0.1:5000

6. Run Streamlit Dashboard
cd dashboard
streamlit run app.py
# Open: http://localhost:8501

📦 Requirements
flask
streamlit
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
pickle-mixin

🌍 Real-World Impact

	•	3 million+ pilgrims attend Hajj annually
	•	Arafat day — highest single-day heatstroke risk globally
	•	2024 Hajj — 1,300+ deaths reported due to heat
	•	This system targets early detection before critical condition

👨‍💻 Developer

Mohammad Saad Nanawala

B.E. Computer Engineering — GEC Gandhinagar (GTU)
CGPA: 8.78

🎯 Target: MTech AI/Data Science — KAUST / KFUPM
🌍 Aligned with Saudi Vision 2030

📄 License

MIT License — Free to use for research and educational purposes.

“Protecting the guests of Allah through the power of Artificial Intelligence” 🕋    
