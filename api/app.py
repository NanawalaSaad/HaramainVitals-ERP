# from flask import Flask, render_template, request, jsonify
# import pickle
# import numpy as np
# import pandas as pd
# from datetime import datetime
# import sys
# import os

# sys.path.append(os.path.join(os.path.dirname(__file__),'..'))
# from erp.database import (
#    get_erp_stats, get_active_alerts, get_pilgrims,
#    get_medical_records, get_devices, get_camps,
#    resolve_alert, add_alert, save_vitals
# )

# app = Flask(__name__)

# # Load models
# # with open(r'D:\HaramainVitals-ERP\models\xgboost_risk_model.pkl', 'rb') as f:
# #    model = pickle.load(f)
# # with open(r'D:\HaramainVitals-ERP\models\scaler.pkl', 'rb') as f:
# #    scaler = pickle.load(f)
# # with open(r'D:\HaramainVitals-ERP\models\feature_names.pkl', 'rb') as f:
# #    feature_names = pickle.load(f)
# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(_file_)))

# with open(os.path.join(BASE_DIR, 'models', 'xgboost_risk_model.pkl'), 'rb') as f:
#    model = pickle.load(f)
# with open(os.path.join(BASE_DIR, 'models', 'scaler.pkl'), 'rb') as f:
#    scaler = pickle.load(f)
# with open(os.path.join(BASE_DIR, 'models', 'feature_names.pkl'), 'rb') as f:
#    feature_names = pickle.load(f)

# RISK_LABELS = {0:'Low', 1:'Medium', 2:'High', 3:'Critical'}
# RISK_COLORS = {0:'#2ecc71', 1:'#c9a84c', 2:'#e67e22', 3:'#e74c3c'}

# ZONE_DATA = [
#    {'zone':'Arafat',    'risk_avg':2.66,'pilgrims':1800,'alerts':15,'temp':46},
#    {'zone':'Jamarat',   'risk_avg':1.50,'pilgrims':1400,'alerts':8, 'temp':45},
#    {'zone':'Mina',      'risk_avg':1.19,'pilgrims':1800,'alerts':5, 'temp':44},
#    {'zone':'Makkah',    'risk_avg':1.09,'pilgrims':2000,'alerts':6, 'temp':43},
#    {'zone':'Madinah',   'risk_avg':0.94,'pilgrims':800, 'alerts':3, 'temp':40},
#    {'zone':'Muzdalifah','risk_avg':1.03,'pilgrims':1000,'alerts':4, 'temp':38},
#    {'zone':'Safa-Marwa','risk_avg':0.67,'pilgrims':1200,'alerts':1, 'temp':28},
# ]

# # ── ROUTES ─────────────────────────────────────────
# @app.route('/')
# def index():
#    return render_template('index.html')

# @app.route('/predict', methods=['GET','POST'])
# def predict():
#    if request.method == 'POST':
#        try:
#            data = request.form
#            input_data = {feat: 0 for feat in feature_names}

#            input_data['age']                          = float(data.get('age', 45))
#            input_data['body_temp_c']                  = float(data.get('body_temp_c', 37.5))
#            input_data['heart_rate_bpm']               = float(data.get('heart_rate_bpm', 90))
#            input_data['spo2_percent']                 = float(data.get('spo2_percent', 97))
#            input_data['total_walking_today_km']       = float(data.get('total_walking_today_km', 5))
#            input_data['time_since_last_water_min']    = float(data.get('time_since_last_water_min', 30))
#            input_data['ambient_temp_c']               = float(data.get('ambient_temp_c', 43))
#            input_data['is_arafat_day']                = float(data.get('is_arafat_day', 0))
#            input_data['arafat_standing_duration_min'] = float(data.get('arafat_standing_duration_min', 0))
#            input_data['gcs_score_estimate']           = float(data.get('gcs_score_estimate', 15))
#            input_data['respiratory_rate_bpm']         = float(data.get('respiratory_rate_bpm', 16))
#            input_data['sweat_rate_index']             = float(data.get('sweat_rate_index', 3))
#            input_data['bmi']                          = float(data.get('bmi', 25))
#            input_data['medication_diuretic']          = float(data.get('medication_diuretic', 0))
#            input_data['medical_history_heatstroke']   = float(data.get('medical_history_heatstroke', 0))
#            input_data['head_covered']                 = float(data.get('head_covered', 1))
#            input_data['jamarat_rounds']               = float(data.get('jamarat_rounds', 0))
#            input_data['tawaf_laps_completed']         = float(data.get('tawaf_laps_completed', 0))

#            hr   = input_data['heart_rate_bpm']
#            rr   = input_data['respiratory_rate_bpm']
#            bt   = input_data['body_temp_c']
#            hi   = input_data['ambient_temp_c'] * 1.1
#            walk = input_data['total_walking_today_km']
#            af   = input_data['arafat_standing_duration_min']
#            tw   = input_data['tawaf_laps_completed']
#            jr   = input_data['jamarat_rounds']
#            wtr  = input_data['time_since_last_water_min']
#            sw   = input_data['sweat_rate_index']
#            age  = input_data['age']
#            bmi  = input_data['bmi']
#            mh   = input_data['medical_history_heatstroke']
#            md   = input_data['medication_diuretic']
#            hc   = input_data['head_covered']
#            afd  = input_data['is_arafat_day']

#            input_data['exertion_index']       = round((walk/28)*0.4+(af/480)*0.3+(tw/28)*0.2+(jr/3)*0.1, 3)
#            input_data['dehydration_index']    = round((wtr/240)*0.6+(sw/10)*0.4, 3)
#            input_data['thermal_stress_index'] = round((bt-37)*0.5+(hi-30)*0.03+0.2, 3)
#            input_data['vulnerability_score']  = round((age/90)*0.4+(bmi/50)*0.2+mh*0.2+md*0.2, 3)
#            input_data['cardiac_stress']       = round(((hr-50)/130)*0.6+((rr-10)/30)*0.4, 3)
#            input_data['arafat_dehydration']   = round(afd*input_data['dehydration_index'], 3)
#            input_data['age_chronic_risk']     = 0.0
#            input_data['heat_exertion_combo']  = round(input_data['thermal_stress_index']*input_data['exertion_index'], 3)
#            input_data['walking_sun_risk']     = round(walk*(1-hc), 3)

#            X        = pd.DataFrame([input_data])[feature_names]
#            X_scaled = scaler.transform(X)
#            pred     = model.predict(X_scaled)[0]
#            prob     = model.predict_proba(X_scaled)[0]

#            result = {
#                'risk_level':  int(pred),
#                'risk_label':  RISK_LABELS[pred],
#                'risk_color':  RISK_COLORS[pred],
#                'probability': round(float(prob[pred])*100, 1),
#                'p_low':       round(float(prob[0])*100, 1),
#                'p_medium':    round(float(prob[1])*100, 1),
#                'p_high':      round(float(prob[2])*100, 1),
#                'p_critical':  round(float(prob[3])*100, 1),
#                'body_temp':   input_data['body_temp_c'],
#                'heart_rate':  input_data['heart_rate_bpm'],
#                'spo2':        input_data['spo2_percent'],
#            }

#            # High/Critical hone pe auto alert save karo
#            if pred >= 2:
#                add_alert(
#                    pilgrim_id='HV-MANUAL',
#                    zone='Manual Entry',
#                    risk_level=RISK_LABELS[pred],
#                    body_temp=input_data['body_temp_c'],
#                    heart_rate=int(input_data['heart_rate_bpm'])
#                )

#            return render_template('result.html', result=result, form=data)
#        except Exception as e:
#            return f"Error: {e}"
#    return render_template('predict.html')

# @app.route('/erp')
# def erp():
#    stats  = get_erp_stats()
#    alerts = get_active_alerts()
#    return render_template('erp.html', stats=stats, zones=ZONE_DATA, alerts=alerts)

# @app.route('/pilgrims')
# def pilgrims():
#    data = get_pilgrims()
#    return render_template('pilgrims.html', pilgrims=data)

# @app.route('/zones')
# def zones():
#    return render_template('zones.html', zones=ZONE_DATA)

# @app.route('/alerts')
# def alerts():
#    data = get_active_alerts()
#    return render_template('alerts.html', alerts=data)

# @app.route('/camps')
# def camps():
#    data = get_camps()
#    return render_template('camps.html', camps=data)

# @app.route('/medical')
# def medical():
#    records = get_medical_records()
#    return render_template('medical.html', records=records)

# @app.route('/hardware')
# def hardware():
#    devices = get_devices()
#    return render_template('hardware.html', devices=devices)

# @app.route('/analytics')
# def analytics():
#    return render_template('analytics.html')

# @app.route('/about')
# def about():
#    return render_template('about.html')

# @app.route('/resolve_alert/<alert_id>')
# def resolve_alert_route(alert_id):
#    resolve_alert(alert_id)
#    return jsonify({'status': 'resolved'})

# @app.route('/api/predict', methods=['POST'])
# def api_predict():
#    data = request.json
#    return jsonify({'status': 'ok', 'risk': 'Medium'})

# if __name__ == '__main__':
#    app.run(debug=True, port=5000)

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import sys
import os
import sqlite3
import random

app = Flask(__name__)

# ── Paths ──────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DB_PATH    = os.path.join(BASE_DIR, 'erp', 'haramain.db')

# ── Load Models ────────────────────────────────────
with open(os.path.join(MODELS_DIR, 'xgboost_risk_model.pkl'), 'rb') as f:
    model = pickle.load(f)
with open(os.path.join(MODELS_DIR, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)
with open(os.path.join(MODELS_DIR, 'feature_names.pkl'), 'rb') as f:
    feature_names = pickle.load(f)

RISK_LABELS = {0:'Low', 1:'Medium', 2:'High', 3:'Critical'}
RISK_COLORS = {0:'#2ecc71', 1:'#c9a84c', 2:'#e67e22', 3:'#e74c3c'}

ZONE_DATA = [
    {'zone':'Arafat',    'risk_avg':2.66,'pilgrims':1800,'alerts':15,'temp':46},
    {'zone':'Jamarat',   'risk_avg':1.50,'pilgrims':1400,'alerts':8, 'temp':45},
    {'zone':'Mina',      'risk_avg':1.19,'pilgrims':1800,'alerts':5, 'temp':44},
    {'zone':'Makkah',    'risk_avg':1.09,'pilgrims':2000,'alerts':6, 'temp':43},
    {'zone':'Madinah',   'risk_avg':0.94,'pilgrims':800, 'alerts':3, 'temp':40},
    {'zone':'Muzdalifah','risk_avg':1.03,'pilgrims':1000,'alerts':4, 'temp':38},
    {'zone':'Safa-Marwa','risk_avg':0.67,'pilgrims':1200,'alerts':1, 'temp':28},
]

# ── DB Functions ───────────────────────────────────
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS pilgrims (
        id TEXT PRIMARY KEY, age INTEGER, gender TEXT,
        origin TEXT, type TEXT, zone TEXT,
        chronic TEXT, mobility TEXT, created_at TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS alerts (
        id TEXT PRIMARY KEY, pilgrim_id TEXT, zone TEXT,
        risk_level TEXT, body_temp REAL, heart_rate INTEGER,
        status TEXT DEFAULT 'Active', created_at TEXT, resolved_at TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS medical_records (
        id TEXT PRIMARY KEY, pilgrim_id TEXT, diagnosis TEXT,
        zone TEXT, status TEXT, notes TEXT, created_at TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS devices (
        id TEXT PRIMARY KEY, zone TEXT, status TEXT,
        battery INTEGER, temp REAL, last_ping TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS camps (
        id TEXT PRIMARY KEY, name TEXT, zone TEXT,
        capacity INTEGER, occupied INTEGER, has_medical INTEGER)''')

    # Seed if empty
    if conn.execute("SELECT COUNT(*) FROM pilgrims").fetchone()[0] == 0:
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        origins = ['South Asian','Southeast Asian','African','GCC Arab','Western']
        zones   = ['Arafat','Jamarat','Makkah','Madinah','Safa-Marwa','Mina']
        random.seed(42)
        for i in range(1, 51):
            c.execute("INSERT INTO pilgrims VALUES (?,?,?,?,?,?,?,?,?)", (
                f'HV-{i:05d}', random.randint(25,80),
                random.choice(['male','female']),
                random.choice(origins), random.choice(['Hajj','Umrah']),
                random.choice(zones), random.choice(['none','diabetes','heart']),
                random.choice(['walking','assisted']), now))

        alerts_data = [
            ('ALT-001','HV-03421','Arafat','Critical',41.2,158,'Active',now,None),
            ('ALT-002','HV-07823','Jamarat','High',40.1,142,'Active',now,None),
            ('ALT-003','HV-01245','Mina','Critical',41.5,162,'Active',now,None),
            ('ALT-004','HV-05632','Makkah','High',39.8,138,'Active',now,None),
            ('ALT-005','HV-09871','Arafat','Critical',41.8,170,'Active',now,None),
        ]
        for a in alerts_data:
            c.execute("INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?)", a)

        medical_data = [
            ('MR-001','HV-03421','Heat Exhaustion','Arafat','Admitted','High temp',now),
            ('MR-002','HV-07823','Dehydration','Jamarat','Treated','IV fluids',now),
            ('MR-003','HV-01245','Heatstroke','Mina','Critical','Unconscious',now),
            ('MR-004','HV-05632','Syncope','Makkah','Stable','Recovering',now),
            ('MR-005','HV-09871','Heatstroke','Arafat','Critical','41.8C on arrival',now),
        ]
        for m in medical_data:
            c.execute("INSERT INTO medical_records VALUES (?,?,?,?,?,?,?)", m)

        devices_data = [
            ('ESP-001','Arafat','Online',78,46.2,now),
            ('ESP-002','Jamarat','Online',65,45.1,now),
            ('ESP-003','Mina','Online',91,44.3,now),
            ('ESP-004','Makkah','Online',54,43.0,now),
            ('ESP-005','Safa-Marwa','Online',88,28.1,now),
            ('ESP-006','Madinah','Offline',12,40.5,now),
            ('ESP-007','Muzdalifah','Online',73,38.2,now),
        ]
        for d in devices_data:
            c.execute("INSERT INTO devices VALUES (?,?,?,?,?,?)", d)

        camps_data = [
            ('C-01','Camp Alpha','Mina',500,423,1),
            ('C-02','Camp Beta','Arafat',400,398,1),
            ('C-03','Camp Gamma','Makkah',600,512,0),
            ('C-04','Camp Delta','Madinah',300,287,1),
            ('C-05','Camp Zeta','Muzdalifah',450,401,0),
        ]
        for camp in camps_data:
            c.execute("INSERT INTO camps VALUES (?,?,?,?,?,?)", camp)

    conn.commit()
    conn.close()

def get_erp_stats():
    conn = get_conn()
    total    = conn.execute("SELECT COUNT(*) FROM pilgrims").fetchone()[0]
    alerts   = conn.execute("SELECT COUNT(*) FROM alerts WHERE status='Active'").fetchone()[0]
    critical = conn.execute("SELECT COUNT(*) FROM alerts WHERE status='Active' AND risk_level='Critical'").fetchone()[0]
    camps    = conn.execute("SELECT COUNT(*) FROM camps").fetchone()[0]
    devices  = conn.execute("SELECT COUNT(*) FROM devices WHERE status='Online'").fetchone()[0]
    conn.close()
    return {'total_pilgrims':total,'active_alerts':alerts,
            'critical_cases':critical,'camps_active':camps,
            'zones_monitored':7,'devices_online':devices}

def get_active_alerts():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM alerts WHERE status='Active' ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_pilgrims():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM pilgrims").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_medical_records():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM medical_records ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_devices():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM devices").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_camps():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM camps").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def resolve_alert(alert_id):
    conn = get_conn()
    now  = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    conn.execute("UPDATE alerts SET status='Resolved', resolved_at=? WHERE id=?", (now, alert_id))
    conn.commit()
    conn.close()

def add_alert(pilgrim_id, zone, risk_level, body_temp, heart_rate):
    conn = get_conn()
    now  = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    aid  = f'ALT-{now.replace(" ","").replace("-","").replace(":","")}'
    conn.execute("INSERT INTO alerts (id,pilgrim_id,zone,risk_level,body_temp,heart_rate,status,created_at) VALUES (?,?,?,?,?,?,?,?)",
                 (aid, pilgrim_id, zone, risk_level, body_temp, heart_rate, 'Active', now))
    conn.commit()
    conn.close()

# ── Init DB on startup ─────────────────────────────
init_db()

# ── ROUTES ─────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET','POST'])
def predict():
    if request.method == 'POST':
        try:
            data = request.form
            input_data = {feat: 0 for feat in feature_names}
            input_data['age']                          = float(data.get('age', 45))
            input_data['body_temp_c']                  = float(data.get('body_temp_c', 37.5))
            input_data['heart_rate_bpm']               = float(data.get('heart_rate_bpm', 90))
            input_data['spo2_percent']                 = float(data.get('spo2_percent', 97))
            input_data['total_walking_today_km']       = float(data.get('total_walking_today_km', 5))
            input_data['time_since_last_water_min']    = float(data.get('time_since_last_water_min', 30))
            input_data['ambient_temp_c']               = float(data.get('ambient_temp_c', 43))
            input_data['is_arafat_day']                = float(data.get('is_arafat_day', 0))
            input_data['arafat_standing_duration_min'] = float(data.get('arafat_standing_duration_min', 0))
            input_data['gcs_score_estimate']           = float(data.get('gcs_score_estimate', 15))
            input_data['respiratory_rate_bpm']         = float(data.get('respiratory_rate_bpm', 16))
            input_data['sweat_rate_index']             = float(data.get('sweat_rate_index', 3))
            input_data['bmi']                          = float(data.get('bmi', 25))
            input_data['medication_diuretic']          = float(data.get('medication_diuretic', 0))
            input_data['medical_history_heatstroke']   = float(data.get('medical_history_heatstroke', 0))
            input_data['head_covered']                 = float(data.get('head_covered', 1))
            input_data['jamarat_rounds']               = float(data.get('jamarat_rounds', 0))
            input_data['tawaf_laps_completed']         = float(data.get('tawaf_laps_completed', 0))

            hr=input_data['heart_rate_bpm']; rr=input_data['respiratory_rate_bpm']
            bt=input_data['body_temp_c'];    hi=input_data['ambient_temp_c']*1.1
            walk=input_data['total_walking_today_km']; af=input_data['arafat_standing_duration_min']
            tw=input_data['tawaf_laps_completed'];     jr=input_data['jamarat_rounds']
            wtr=input_data['time_since_last_water_min']; sw=input_data['sweat_rate_index']
            age=input_data['age']; bmi=input_data['bmi']
            mh=input_data['medical_history_heatstroke']; md=input_data['medication_diuretic']
            hc=input_data['head_covered']; afd=input_data['is_arafat_day']

            input_data['exertion_index']       = round((walk/28)*0.4+(af/480)*0.3+(tw/28)*0.2+(jr/3)*0.1,3)
            input_data['dehydration_index']    = round((wtr/240)*0.6+(sw/10)*0.4,3)
            input_data['thermal_stress_index'] = round((bt-37)*0.5+(hi-30)*0.03+0.2,3)
            input_data['vulnerability_score']  = round((age/90)*0.4+(bmi/50)*0.2+mh*0.2+md*0.2,3)
            input_data['cardiac_stress']       = round(((hr-50)/130)*0.6+((rr-10)/30)*0.4,3)
            input_data['arafat_dehydration']   = round(afd*input_data['dehydration_index'],3)
            input_data['age_chronic_risk']     = 0.0
            input_data['heat_exertion_combo']  = round(input_data['thermal_stress_index']*input_data['exertion_index'],3)
            input_data['walking_sun_risk']     = round(walk*(1-hc),3)

            X=pd.DataFrame([input_data])[feature_names]
            X_scaled=scaler.transform(X)
            pred=model.predict(X_scaled)[0]
            prob=model.predict_proba(X_scaled)[0]

            result={
                'risk_level':int(pred),'risk_label':RISK_LABELS[pred],
                'risk_color':RISK_COLORS[pred],
                'probability':round(float(prob[pred])*100,1),
                'p_low':round(float(prob[0])*100,1),
                'p_medium':round(float(prob[1])*100,1),
                'p_high':round(float(prob[2])*100,1),
                'p_critical':round(float(prob[3])*100,1),
                'body_temp':input_data['body_temp_c'],
                'heart_rate':input_data['heart_rate_bpm'],
                'spo2':input_data['spo2_percent'],
            }
            if pred>=2:
                add_alert('HV-MANUAL','Manual Entry',RISK_LABELS[pred],
                         input_data['body_temp_c'],int(input_data['heart_rate_bpm']))
            return render_template('result.html', result=result, form=data)
        except Exception as e:
            return f"Error: {e}"
    return render_template('predict.html')

@app.route('/erp')
def erp():
    return render_template('erp.html', stats=get_erp_stats(), zones=ZONE_DATA, alerts=get_active_alerts())

@app.route('/pilgrims')
def pilgrims():
    return render_template('pilgrims.html', pilgrims=get_pilgrims())

@app.route('/zones')
def zones():
    return render_template('zones.html', zones=ZONE_DATA)

@app.route('/alerts')
def alerts():
    return render_template('alerts.html', alerts=get_active_alerts())

@app.route('/camps')
def camps():
    return render_template('camps.html', camps=get_camps())

@app.route('/medical')
def medical():
    return render_template('medical.html', records=get_medical_records())

@app.route('/hardware')
def hardware():
    return render_template('hardware.html', devices=get_devices())

@app.route('/analytics')
def analytics():
    return render_template('analytics.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/resolve_alert/<alert_id>')
def resolve_alert_route(alert_id):
    resolve_alert(alert_id)
    return jsonify({'status':'resolved'})

@app.route('/api/predict', methods=['POST'])
def api_predict():
    return jsonify({'status':'ok','risk':'Medium'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)