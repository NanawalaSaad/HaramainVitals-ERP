import sqlite3
import os
from datetime import datetime
import random

DB_PATH = r'D:\HaramainVitals-ERP\erp\haramain.db'

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# ════════════════════════════════════════════════════
# CREATE TABLES
# ════════════════════════════════════════════════════
def create_tables():
    conn = get_conn()
    c = conn.cursor()

    # Pilgrims table
    c.execute('''CREATE TABLE IF NOT EXISTS pilgrims (
        id          TEXT PRIMARY KEY,
        age         INTEGER,
        gender      TEXT,
        origin      TEXT,
        type        TEXT,
        zone        TEXT,
        chronic     TEXT,
        mobility    TEXT,
        created_at  TEXT
    )''')

    # Vitals log — har reading save hogi
    c.execute('''CREATE TABLE IF NOT EXISTS vitals_log (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        pilgrim_id      TEXT,
        body_temp       REAL,
        heart_rate      INTEGER,
        spo2            REAL,
        resp_rate       INTEGER,
        sweat_index     REAL,
        gcs_score       INTEGER,
        ambient_temp    REAL,
        risk_level      INTEGER,
        risk_label      TEXT,
        confidence      REAL,
        zone            TEXT,
        timestamp       TEXT
    )''')

    # Alerts table
    c.execute('''CREATE TABLE IF NOT EXISTS alerts (
        id              TEXT PRIMARY KEY,
        pilgrim_id      TEXT,
        zone            TEXT,
        risk_level      TEXT,
        body_temp       REAL,
        heart_rate      INTEGER,
        status          TEXT DEFAULT 'Active',
        created_at      TEXT,
        resolved_at     TEXT
    )''')

    # Medical records
    c.execute('''CREATE TABLE IF NOT EXISTS medical_records (
        id          TEXT PRIMARY KEY,
        pilgrim_id  TEXT,
        diagnosis   TEXT,
        zone        TEXT,
        status      TEXT,
        notes       TEXT,
        created_at  TEXT
    )''')

    # IoT Devices
    c.execute('''CREATE TABLE IF NOT EXISTS devices (
        id          TEXT PRIMARY KEY,
        zone        TEXT,
        status      TEXT,
        battery     INTEGER,
        temp        REAL,
        last_ping   TEXT
    )''')

    # Camps
    c.execute('''CREATE TABLE IF NOT EXISTS camps (
        id          TEXT PRIMARY KEY,
        name        TEXT,
        zone        TEXT,
        capacity    INTEGER,
        occupied    INTEGER,
        has_medical INTEGER
    )''')

    conn.commit()
    conn.close()
    print("✓ Tables created!")

# ════════════════════════════════════════════════════
# SEED DATA — Pehli baar run karoge toh data bharo
# ════════════════════════════════════════════════════
def seed_data():
    conn = get_conn()
    c = conn.cursor()

    # Check agar already data hai
    c.execute("SELECT COUNT(*) FROM pilgrims")
    if c.fetchone()[0] > 0:
        print("Data already exists — skipping seed")
        conn.close()
        return

    random.seed(42)
    origins  = ['South Asian','Southeast Asian','African','GCC Arab','Western','Central Asian']
    zones    = ['Arafat','Jamarat','Makkah','Madinah','Safa-Marwa','Mina','Muzdalifah']
    chronics = ['none','diabetes','hypertension','heart','asthma','kidney']
    now      = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # 100 pilgrims
    for i in range(1, 101):
        c.execute('''INSERT INTO pilgrims VALUES (?,?,?,?,?,?,?,?,?)''', (
            f'HV-{i:05d}',
            random.randint(25, 80),
            random.choice(['male','female']),
            random.choice(origins),
            random.choice(['Hajj','Umrah']),
            random.choice(zones),
            random.choice(chronics),
            random.choice(['walking','assisted','wheelchair']),
            now
        ))

    # Vitals log — 5 readings per pilgrim
    risk_labels = {0:'Low',1:'Medium',2:'High',3:'Critical'}
    for i in range(1, 101):
        for _ in range(5):
            risk = random.choice([0,0,1,1,2,3])
            c.execute('''INSERT INTO vitals_log
                (pilgrim_id,body_temp,heart_rate,spo2,resp_rate,
                 sweat_index,gcs_score,ambient_temp,risk_level,
                 risk_label,confidence,zone,timestamp)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''', (
                f'HV-{i:05d}',
                round(random.uniform(37.0,41.5),1),
                random.randint(72,160),
                round(random.uniform(92,99),1),
                random.randint(14,35),
                round(random.uniform(1,8),1),
                random.randint(10,15),
                round(random.uniform(38,46),1),
                risk,
                risk_labels[risk],
                round(random.uniform(0.75,0.98),2),
                random.choice(zones),
                now
            ))

    # Alerts
    alert_data = [
        ('ALT-001','HV-03421','Arafat', 'Critical',41.2,158,'Active',  now,None),
        ('ALT-002','HV-07823','Jamarat','High',    40.1,142,'Active',  now,None),
        ('ALT-003','HV-01245','Mina',   'Critical',41.5,162,'Active',  now,None),
        ('ALT-004','HV-05632','Makkah', 'High',    39.8,138,'Active',  now,None),
        ('ALT-005','HV-09871','Arafat', 'Critical',41.8,170,'Active',  now,None),
        ('ALT-006','HV-02341','Jamarat','High',    40.3,145,'Resolved',now,now),
        ('ALT-007','HV-06782','Mina',   'High',    39.9,140,'Resolved',now,now),
    ]
    for a in alert_data:
        c.execute('''INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?)''', a)

    # Medical records
    medical_data = [
        ('MR-001','HV-03421','Heat Exhaustion','Arafat', 'Admitted','High temp, fatigue',         now),
        ('MR-002','HV-07823','Dehydration',    'Jamarat','Treated', 'IV fluids administered',     now),
        ('MR-003','HV-01245','Heatstroke',     'Mina',   'Critical','Unconscious on arrival',     now),
        ('MR-004','HV-05632','Syncope',        'Makkah', 'Stable',  'Regained consciousness',     now),
        ('MR-005','HV-09871','Heatstroke',     'Arafat', 'Critical','Body temp 41.8°C on arrival',now),
    ]
    for m in medical_data:
        c.execute('''INSERT INTO medical_records VALUES (?,?,?,?,?,?,?)''', m)

    # Devices
    device_data = [
        ('ESP-001','Arafat',    'Online', 78,46.2,now),
        ('ESP-002','Jamarat',   'Online', 65,45.1,now),
        ('ESP-003','Mina',      'Online', 91,44.3,now),
        ('ESP-004','Makkah',    'Online', 54,43.0,now),
        ('ESP-005','Safa-Marwa','Online', 88,28.1,now),
        ('ESP-006','Madinah',   'Offline',12,40.5,now),
        ('ESP-007','Muzdalifah','Online', 73,38.2,now),
    ]
    for d in device_data:
        c.execute('''INSERT INTO devices VALUES (?,?,?,?,?,?)''', d)

    # Camps
    camp_data = [
        ('C-01','Camp Alpha','Mina',      500,423,1),
        ('C-02','Camp Beta', 'Arafat',    400,398,1),
        ('C-03','Camp Gamma','Makkah',    600,512,0),
        ('C-04','Camp Delta','Madinah',   300,287,1),
        ('C-05','Camp Zeta', 'Muzdalifah',450,401,0),
    ]
    for camp in camp_data:
        c.execute('''INSERT INTO camps VALUES (?,?,?,?,?,?)''', camp)

    conn.commit()
    conn.close()
    print("✓ Seed data inserted!")

# ════════════════════════════════════════════════════
# QUERY FUNCTIONS — app.py ye use karega
# ════════════════════════════════════════════════════
def get_pilgrims():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM pilgrims").fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_active_alerts():
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM alerts WHERE status='Active' ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_medical_records():
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM medical_records ORDER BY created_at DESC"
    ).fetchall()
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

def get_erp_stats():
    conn = get_conn()
    total    = conn.execute("SELECT COUNT(*) FROM pilgrims").fetchone()[0]
    alerts   = conn.execute("SELECT COUNT(*) FROM alerts WHERE status='Active'").fetchone()[0]
    critical = conn.execute("SELECT COUNT(*) FROM alerts WHERE status='Active' AND risk_level='Critical'").fetchone()[0]
    camps    = conn.execute("SELECT COUNT(*) FROM camps").fetchone()[0]
    devices  = conn.execute("SELECT COUNT(*) FROM devices WHERE status='Online'").fetchone()[0]
    conn.close()
    return {
        'total_pilgrims':  total,
        'active_alerts':   alerts,
        'critical_cases':  critical,
        'camps_active':    camps,
        'zones_monitored': 7,
        'devices_online':  devices,
    }

def save_vitals(pilgrim_id, vitals_dict):
    conn = get_conn()
    now  = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    conn.execute('''INSERT INTO vitals_log
        (pilgrim_id,body_temp,heart_rate,spo2,resp_rate,
         sweat_index,gcs_score,ambient_temp,risk_level,
         risk_label,confidence,zone,timestamp)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''', (
        pilgrim_id,
        vitals_dict.get('body_temp',0),
        vitals_dict.get('heart_rate',0),
        vitals_dict.get('spo2',0),
        vitals_dict.get('resp_rate',0),
        vitals_dict.get('sweat',0),
        vitals_dict.get('gcs',0),
        vitals_dict.get('ambient_temp',0),
        vitals_dict.get('risk_level',0),
        vitals_dict.get('risk_label',''),
        vitals_dict.get('confidence',0),
        vitals_dict.get('zone',''),
        now
    ))
    conn.commit()
    conn.close()

def resolve_alert(alert_id):
    conn = get_conn()
    now  = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    conn.execute(
        "UPDATE alerts SET status='Resolved', resolved_at=? WHERE id=?",
        (now, alert_id)
    )
    conn.commit()
    conn.close()

def add_alert(pilgrim_id, zone, risk_level, body_temp, heart_rate):
    conn = get_conn()
    now  = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    alert_id = f'ALT-{now.replace(" ","").replace("-","").replace(":","")}'
    conn.execute(
        '''INSERT INTO alerts
           (id,pilgrim_id,zone,risk_level,body_temp,heart_rate,status,created_at)
           VALUES (?,?,?,?,?,?,?,?)''',
        (alert_id, pilgrim_id, zone, risk_level, body_temp, heart_rate, 'Active', now)
    )
    conn.commit()
    conn.close()

def get_vitals_history(pilgrim_id):
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM vitals_log WHERE pilgrim_id=? ORDER BY timestamp DESC LIMIT 20",
        (pilgrim_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

# ════════════════════════════════════════════════════
# INIT — Run karo ek baar
# ════════════════════════════════════════════════════
if __name__ == '__main__':
    create_tables()
    seed_data()
    print("\n✅ Database ready!")
    print(f"📁 Location: {DB_PATH}")
    print(f"📊 Tables: pilgrims, vitals_log, alerts, medical_records, devices, camps")