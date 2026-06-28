import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import random
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ─────────────────────────────────────
st.set_page_config(
    page_title="HaramainVitals-ERP",
    page_icon="🕋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Theme CSS ────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #DBD4FF; }
  [data-testid="stSidebar"]          { background: #2D2B55; }
  [data-testid="stSidebar"] *        { color: #a8b2c1 !important; }
  .metric-card {
    background: white; border-radius: 14px;
    padding: 20px; text-align: center;
    box-shadow: 0 2px 12px rgba(45,43,85,0.08);
    margin-bottom: 12px;
  }
  .metric-val   { font-size: 2rem; font-weight: 800; color: #2D2B55; }
  .metric-label { font-size: 0.8rem; color: #6c757d; margin-top: 4px; }
  h1,h2,h3 { color: #2D2B55 !important; }
</style>
""", unsafe_allow_html=True)

# ── Constants ────────────────────────────────────────
RISK_COLORS = {0:'#2ecc71', 1:'#c9a84c', 2:'#e67e22', 3:'#e74c3c'}
RISK_LABELS = {0:'Low', 1:'Medium', 2:'High', 3:'Critical'}

# ── Load Data ────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv(r'D:\HaramainVitals-ERP\data\raw\haramain_vitals_2026.csv')

@st.cache_resource
def load_model():
    with open(r'D:\HaramainVitals-ERP\models\xgboost_risk_model.pkl','rb') as f:
        model = pickle.load(f)
    with open(r'D:\HaramainVitals-ERP\models\scaler.pkl','rb') as f:
        scaler = pickle.load(f)
    with open(r'D:\HaramainVitals-ERP\models\feature_names.pkl','rb') as f:
        features = pickle.load(f)
    return model, scaler, features

df            = load_data()
model, scaler, feature_names = load_model()

# ── Sidebar ──────────────────────────────────────────
st.sidebar.markdown("## 🕋 HaramainVitals-ERP")
st.sidebar.markdown("*Pilgrim Safety Platform*")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigation", [
    "📊 Dashboard",
    "🔍 Risk Predictor",
    "🗺 Zone Analysis",
    "👤 Pilgrim Insights",
    "📈 Model Performance",
    "🔔 Alerts Monitor",
    "🏥 Medical Records",
    "🔧 Hardware Status",
    "🏕️ Camp Management",
    "👥 Pilgrim Registry",
    "ℹ️ About",
])

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset:** {len(df):,} pilgrims")
st.sidebar.markdown(f"**Model:** XGBoost (90% acc)")
st.sidebar.markdown(f"**Zones:** 7 Sacred Zones")

# ════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD
# ════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.title("📊 HaramainVitals-ERP Dashboard")
    st.markdown("*Real-time Heatstroke Prevention — Hajj & Umrah*")

    c1,c2,c3,c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val">10,000</div>
            <div class="metric-label">Total Pilgrims</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        critical = (df['heatstroke_risk']==3).sum()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val" style="color:#e74c3c">{critical}</div>
            <div class="metric-label">Critical Cases</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val" style="color:#2ecc71">90%</div>
            <div class="metric-label">Model Accuracy</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        avg_temp = df['body_temp_c'].mean()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-val" style="color:#e67e22">{avg_temp:.1f}°C</div>
            <div class="metric-label">Avg Body Temp</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Risk Distribution")
        vc = df['heatstroke_risk'].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6,4))
        fig.patch.set_facecolor('#f8f6ff')
        ax.set_facecolor('#f8f6ff')
        bars = ax.bar(
            [RISK_LABELS[i] for i in vc.index],
            vc.values,
            color=[RISK_COLORS[i] for i in vc.index],
            alpha=0.85, edgecolor='white', linewidth=1.5
        )
        for bar, val in zip(bars, vc.values):
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height()+30,
                    f'{val:,}', ha='center', fontsize=10, fontweight='600')
        ax.set_ylabel('Pilgrim Count')
        ax.grid(axis='y', alpha=0.3)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("🌡️ Zone Risk Heatmap")
        pivot = df.pivot_table(
            values='heatstroke_risk',
            index='location_zone',
            columns='pilgrimage_type',
            aggfunc='mean'
        ).round(2)
        zone_order = ['arafat','jamarat','mina','makkah','madinah','muzdalifah','safa_marwa']
        pivot = pivot.reindex([z for z in zone_order if z in pivot.index])
        fig, ax = plt.subplots(figsize=(6,4))
        fig.patch.set_facecolor('#f8f6ff')
        sns.heatmap(pivot, ax=ax, cmap='YlOrRd', annot=True, fmt='.2f', linewidths=0.5)
        ax.set_title('Avg Risk by Zone', fontsize=11)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.subheader("⌚ Wearable Vitals Summary")
    v1,v2,v3,v4,v5 = st.columns(5)
    vitals = [
        (v1,"Body Temp",  f"{df['body_temp_c'].mean():.1f}°C",        "#e74c3c"),
        (v2,"Heart Rate", f"{df['heart_rate_bpm'].mean():.0f} bpm",    "#e67e22"),
        (v3,"SpO2",       f"{df['spo2_percent'].mean():.1f}%",         "#2ecc71"),
        (v4,"Resp Rate",  f"{df['respiratory_rate_bpm'].mean():.0f}",  "#2D2B55"),
        (v5,"GCS Score",  f"{df['gcs_score_estimate'].mean():.1f}",    "#9b59b6"),
    ]
    for col, label, val, color in vitals:
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-val" style="color:{color}">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════
# PAGE 2 — RISK PREDICTOR
# ════════════════════════════════════════════════════
elif page == "🔍 Risk Predictor":
    st.title("🔍 Real-Time Risk Predictor")
    st.markdown("*Enter pilgrim vitals to get instant ML prediction*")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("👤 Profile")
        age      = st.slider("Age", 18, 90, 45)
        bmi      = st.slider("BMI", 15.0, 50.0, 25.0)
        med_hist = st.selectbox("Prev Heatstroke?", ["No","Yes"])
        diuretic = st.selectbox("Diuretic Medication?", ["No","Yes"])

    with col2:
        st.subheader("⌚ Vitals")
        body_temp  = st.slider("Body Temp (°C)", 36.0, 42.5, 37.5, 0.1)
        heart_rate = st.slider("Heart Rate (bpm)", 50, 180, 90)
        spo2       = st.slider("SpO2 (%)", 88.0, 100.0, 97.0, 0.1)
        resp_rate  = st.slider("Respiratory Rate", 10, 40, 16)
        sweat      = st.slider("Sweat Rate (0-10)", 0.0, 10.0, 3.0, 0.1)
        gcs        = st.slider("GCS Score (3-15)", 3, 15, 15)

    with col3:
        st.subheader("🕋 Ritual + Environment")
        ambient_temp = st.slider("Ambient Temp (°C)", 24, 52, 43)
        walking      = st.slider("Walking Today (km)", 0.0, 28.0, 5.0, 0.1)
        water_min    = st.slider("Since Last Water (min)", 0, 240, 30)
        arafat_day   = st.selectbox("Arafat Day?", ["No","Yes"])
        arafat_min   = st.slider("Arafat Standing (min)", 0, 480, 0)
        jamarat      = st.selectbox("Jamarat Rounds", [0,1,2,3])
        tawaf        = st.selectbox("Tawaf Laps", [0,7,14,21,28])
        head_covered = st.selectbox("Head Covered?", ["Yes","No"])

    st.markdown("---")

    if st.button("🧠 Predict Heatstroke Risk", use_container_width=True):
        input_data = {feat: 0.0 for feat in feature_names}
        input_data['age']                          = float(age)
        input_data['bmi']                          = float(bmi)
        input_data['body_temp_c']                  = float(body_temp)
        input_data['heart_rate_bpm']               = float(heart_rate)
        input_data['spo2_percent']                 = float(spo2)
        input_data['respiratory_rate_bpm']         = float(resp_rate)
        input_data['sweat_rate_index']             = float(sweat)
        input_data['gcs_score_estimate']           = float(gcs)
        input_data['ambient_temp_c']               = float(ambient_temp)
        input_data['total_walking_today_km']       = float(walking)
        input_data['time_since_last_water_min']    = float(water_min)
        input_data['is_arafat_day']                = 1.0 if arafat_day=="Yes" else 0.0
        input_data['arafat_standing_duration_min'] = float(arafat_min)
        input_data['jamarat_rounds']               = float(jamarat)
        input_data['tawaf_laps_completed']         = float(tawaf)
        input_data['head_covered']                 = 1.0 if head_covered=="Yes" else 0.0
        input_data['medical_history_heatstroke']   = 1.0 if med_hist=="Yes" else 0.0
        input_data['medication_diuretic']          = 1.0 if diuretic=="Yes" else 0.0

        hi          = ambient_temp * 1.1
        exertion    = ((walking/28)*0.4+(arafat_min/480)*0.3+(tawaf/28)*0.2+(jamarat/3)*0.1)
        dehydration = ((water_min/240)*0.6+(sweat/10)*0.4)
        thermal     = ((body_temp-37)*0.5+(hi-30)*0.03+0.2)
        vuln        = ((age/90)*0.4+(bmi/50)*0.2+(1 if med_hist=="Yes" else 0)*0.2+(1 if diuretic=="Yes" else 0)*0.2)
        cardiac     = (((heart_rate-50)/130)*0.6+((resp_rate-10)/30)*0.4)
        hc          = 1.0 if head_covered=="Yes" else 0.0
        afd         = 1.0 if arafat_day=="Yes" else 0.0

        input_data['exertion_index']       = round(exertion,3)
        input_data['dehydration_index']    = round(dehydration,3)
        input_data['thermal_stress_index'] = round(thermal,3)
        input_data['vulnerability_score']  = round(vuln,3)
        input_data['cardiac_stress']       = round(cardiac,3)
        input_data['arafat_dehydration']   = round(afd*dehydration,3)
        input_data['age_chronic_risk']     = 0.0
        input_data['heat_exertion_combo']  = round(thermal*exertion,3)
        input_data['walking_sun_risk']     = round(walking*(1-hc),3)

        X        = pd.DataFrame([input_data])[feature_names]
        X_scaled = scaler.transform(X)
        pred     = model.predict(X_scaled)[0]
        prob     = model.predict_proba(X_scaled)[0]

        r1,r2,r3,r4 = st.columns(4)
        with r1:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-val" style="color:{RISK_COLORS[pred]}">{RISK_LABELS[pred]}</div>
                <div class="metric-label">Risk Level</div>
            </div>""", unsafe_allow_html=True)
        with r2:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-val">{prob[pred]*100:.1f}%</div>
                <div class="metric-label">Confidence</div>
            </div>""", unsafe_allow_html=True)
        with r3:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-val" style="color:#e74c3c">{prob[3]*100:.1f}%</div>
                <div class="metric-label">P(Critical)</div>
            </div>""", unsafe_allow_html=True)
        with r4:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-val" style="color:#2ecc71">{prob[0]*100:.1f}%</div>
                <div class="metric-label">P(Low)</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("📊 Risk Probability Breakdown")
        for i,(label,color) in enumerate(zip(
            ['Low','Medium','High','Critical'],
            ['#2ecc71','#c9a84c','#e67e22','#e74c3c']
        )):
            st.markdown(f"**{label}** — {prob[i]*100:.1f}%")
            st.progress(float(prob[i]))

        st.markdown("---")
        st.subheader("💡 Recommendation")
        recs = {
            0:"✅ **Low Risk** — Pilgrim safe. Ensure water every 20 min. Continue monitoring.",
            1:"⚠️ **Medium Risk** — Move to shade. Increase water intake. Monitor every 10 min.",
            2:"🔶 **High Risk** — Cooling station immediately. Cold packs. Contact medical team.",
            3:"🚨 **CRITICAL** — EMERGENCY! Dispatch team NOW. Aggressive cooling. Do NOT leave alone."
        }
        bg = {0:'#e8faf0',1:'#fef9e7',2:'#fef0e0',3:'#fde8e8'}
        st.markdown(f"""<div style="background:{bg[pred]};padding:16px;
            border-radius:10px;font-size:0.95rem;">{recs[pred]}</div>""",
            unsafe_allow_html=True)

# ════════════════════════════════════════════════════
# PAGE 3 — ZONE ANALYSIS
# ════════════════════════════════════════════════════
elif page == "🗺️ Zone Analysis":
    st.title("🗺️ Zone-wise Risk Analysis")

    zone_stats = df.groupby('location_zone').agg(
        avg_risk      =('heatstroke_risk','mean'),
        pilgrim_count =('heatstroke_risk','count'),
        avg_temp      =('ambient_temp_c','mean'),
        critical_count=('heatstroke_risk', lambda x: (x==3).sum())
    ).round(2).sort_values('avg_risk', ascending=False)

    cols = st.columns(3)
    for i,(zone,row) in enumerate(zone_stats.iterrows()):
        risk  = row['avg_risk']
        color = '#e74c3c' if risk>=2 else '#e67e22' if risk>=1.5 else '#c9a84c' if risk>=1 else '#2ecc71'
        label = 'Critical' if risk>=2 else 'High' if risk>=1.5 else 'Medium' if risk>=1 else 'Low'
        with cols[i%3]:
            st.markdown(f"""
            <div class="metric-card" style="border-left:4px solid {color};">
                <div style="font-weight:700;color:#2D2B55;">{zone.upper()}</div>
                <div style="color:{color};font-size:1.5rem;font-weight:800;">{risk}</div>
                <div style="font-size:0.75rem;color:#6c757d;">{label}</div>
                <div style="margin-top:8px;font-size:0.78rem;color:#444;text-align:left;">
                    👥 {int(row['pilgrim_count']):,} pilgrims<br>
                    🌡️ {row['avg_temp']:.1f}°C avg<br>
                    🚨 {int(row['critical_count'])} critical
                </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📊 Zone Risk Comparison")
    fig, axes = plt.subplots(1,2, figsize=(14,5))
    fig.patch.set_facecolor('#f8f6ff')
    colors = ['#e74c3c' if r>=2 else '#e67e22' if r>=1.5
              else '#c9a84c' if r>=1 else '#2ecc71'
              for r in zone_stats['avg_risk']]
    axes[0].barh(zone_stats.index, zone_stats['avg_risk'], color=colors, alpha=0.85)
    axes[0].set_title('Avg Risk Score by Zone')
    axes[0].set_facecolor('#f8f6ff')
    axes[0].grid(axis='x', alpha=0.3)
    axes[1].bar(zone_stats.index, zone_stats['critical_count'], color='#e74c3c', alpha=0.75)
    axes[1].set_title('Critical Cases by Zone')
    axes[1].set_facecolor('#f8f6ff')
    axes[1].tick_params(axis='x', rotation=30)
    axes[1].grid(axis='y', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════
# PAGE 4 — PILGRIM INSIGHTS
# ════════════════════════════════════════════════════
elif page == "👤 Pilgrim Insights":
    st.title("👤 Pilgrim Insights")

    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Age vs Risk")
        fig, ax = plt.subplots(figsize=(6,4))
        fig.patch.set_facecolor('#f8f6ff')
        ax.set_facecolor('#f8f6ff')
        for r in range(4):
            data = df[df['heatstroke_risk']==r]['age']
            ax.hist(data, bins=25, alpha=0.5,
                    color=RISK_COLORS[r], label=RISK_LABELS[r], density=True)
        ax.set_xlabel('Age')
        ax.set_ylabel('Density')
        ax.legend(fontsize=8, framealpha=0)
        ax.grid(alpha=0.2)
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Hydration vs Risk")
        hyd = df.groupby(['hydration_level','heatstroke_risk']).size().unstack(fill_value=0)
        hyd_pct = hyd.div(hyd.sum(axis=1),axis=0)*100
        hyd_pct = hyd_pct.reindex(['low','adequate','high'])
        fig, ax = plt.subplots(figsize=(6,4))
        fig.patch.set_facecolor('#f8f6ff')
        ax.set_facecolor('#f8f6ff')
        hyd_pct.plot(kind='bar', ax=ax, stacked=True,
                     color=[RISK_COLORS[i] for i in range(4)], alpha=0.85)
        ax.set_xlabel('Hydration Level')
        ax.set_ylabel('% Pilgrims')
        ax.tick_params(axis='x', rotation=0)
        ax.legend([RISK_LABELS[i] for i in range(4)], fontsize=8, framealpha=0)
        ax.grid(axis='y', alpha=0.2)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    col3,col4 = st.columns(2)
    with col3:
        st.subheader("Origin Climate vs Risk")
        climate = df.groupby('origin_climate')['heatstroke_risk'].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(6,3))
        fig.patch.set_facecolor('#f8f6ff')
        ax.set_facecolor('#f8f6ff')
        ax.bar(climate.index, climate.values,
               color=['#e74c3c','#e67e22','#2ecc71'], alpha=0.85)
        ax.set_ylabel('Avg Risk Score')
        ax.grid(axis='y', alpha=0.2)
        for i,v in enumerate(climate.values):
            ax.text(i, v+0.02, f'{v:.2f}', ha='center', fontsize=10, fontweight='600')
        st.pyplot(fig)
        plt.close()

    with col4:
        st.subheader("Arafat Day Impact")
        arafat = df.groupby(['is_arafat_day','heatstroke_risk']).size().unstack(fill_value=0)
        arafat_pct = arafat.div(arafat.sum(axis=1),axis=0)*100
        fig, ax = plt.subplots(figsize=(6,3))
        fig.patch.set_facecolor('#f8f6ff')
        ax.set_facecolor('#f8f6ff')
        arafat_pct.plot(kind='bar', ax=ax, stacked=True,
                        color=[RISK_COLORS[i] for i in range(4)], alpha=0.85)
        ax.set_xticklabels(['Not Arafat Day','Arafat Day'], rotation=0)
        ax.set_ylabel('% Pilgrims')
        ax.legend([RISK_LABELS[i] for i in range(4)], fontsize=8, framealpha=0)
        ax.grid(axis='y', alpha=0.2)
        st.pyplot(fig)
        plt.close()

# ════════════════════════════════════════════════════
# PAGE 5 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")

    m1,m2,m3,m4 = st.columns(4)
    for col,label,val,color in [
        (m1,"Accuracy","89.90%","#2D2B55"),
        (m2,"F1 Score","0.8993","#2ecc71"),
        (m3,"Critical Precision","0.96","#e74c3c"),
        (m4,"Macro Avg","0.90","#c9a84c"),
    ]:
        with col:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-val" style="color:{color}">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    col1,col2 = st.columns(2)
    with col1:
        st.subheader("Per-Class Accuracy")
        fig, ax = plt.subplots(figsize=(6,4))
        fig.patch.set_facecolor('#f8f6ff')
        ax.set_facecolor('#f8f6ff')
        bars = ax.bar(['Low','Medium','High','Critical'],
                      [91.6,89.5,89.3,88.0],
                      color=[RISK_COLORS[i] for i in range(4)], alpha=0.85)
        ax.set_ylabel('Accuracy %')
        ax.set_ylim(0,105)
        ax.grid(axis='y', alpha=0.3)
        for bar,val in zip(bars,[91.6,89.5,89.3,88.0]):
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height()+0.5,
                    f'{val}%', ha='center', fontsize=11, fontweight='600')
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Classification Report")
        st.dataframe(pd.DataFrame({
            'Class':     ['Low','Medium','High','Critical'],
            'Precision': [0.94,0.88,0.86,0.96],
            'Recall':    [0.92,0.89,0.89,0.88],
            'F1-Score':  [0.93,0.88,0.88,0.92],
            'Support':   [573,731,496,200]
        }), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("🔑 Top 10 Feature Importance")
    importance_df = pd.DataFrame({
        'Feature':    feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).head(10)
    engineered = ['cardiac_stress','thermal_stress_index','exertion_index',
                  'dehydration_index','vulnerability_score','arafat_dehydration',
                  'age_chronic_risk','heat_exertion_combo','walking_sun_risk']
    fig, ax = plt.subplots(figsize=(10,5))
    fig.patch.set_facecolor('#f8f6ff')
    ax.set_facecolor('#f8f6ff')
    colors = ['#c9a84c' if f in engineered else '#2D2B55' for f in importance_df['Feature']]
    ax.barh(importance_df['Feature'], importance_df['Importance'], color=colors, alpha=0.85)
    ax.set_xlabel('Importance Score')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    import matplotlib.patches as mpatches
    ax.legend(handles=[
        mpatches.Patch(color='#c9a84c', label='Engineered'),
        mpatches.Patch(color='#2D2B55', label='Original')
    ], framealpha=0)
    st.pyplot(fig)
    plt.close()
# ════════════════════════════════════════════════════
# PAGE 6 — ALERTS MONITOR
# ════════════════════════════════════════════════════
elif page == "🔔 Alerts Monitor":
   st.title("🔔 Active Alerts Monitor")

   alerts = [
       {'id':'ALT-001','pilgrim':'HV-03421','zone':'Arafat',  'risk':'Critical','time':'10:32 AM','temp':41.2,'hr':158},
       {'id':'ALT-002','pilgrim':'HV-07823','zone':'Jamarat', 'risk':'High',    'time':'10:28 AM','temp':40.1,'hr':142},
       {'id':'ALT-003','pilgrim':'HV-01245','zone':'Mina',    'risk':'Critical','time':'10:15 AM','temp':41.5,'hr':162},
       {'id':'ALT-004','pilgrim':'HV-05632','zone':'Makkah',  'risk':'High',    'time':'10:05 AM','temp':39.8,'hr':138},
       {'id':'ALT-005','pilgrim':'HV-09871','zone':'Arafat',  'risk':'Critical','time':'09:58 AM','temp':41.8,'hr':170},
   ]

   c1,c2,c3 = st.columns(3)
   critical_count = sum(1 for a in alerts if a['risk']=='Critical')
   high_count     = sum(1 for a in alerts if a['risk']=='High')
   with c1:
       st.markdown(f"""<div class="metric-card">
           <div class="metric-val" style="color:#e74c3c">{critical_count}</div>
           <div class="metric-label">Critical Alerts</div>
       </div>""", unsafe_allow_html=True)
   with c2:
       st.markdown(f"""<div class="metric-card">
           <div class="metric-val" style="color:#e67e22">{high_count}</div>
           <div class="metric-label">High Alerts</div>
       </div>""", unsafe_allow_html=True)
   with c3:
       st.markdown(f"""<div class="metric-card">
           <div class="metric-val" style="color:#2D2B55">{len(alerts)}</div>
           <div class="metric-label">Total Active</div>
       </div>""", unsafe_allow_html=True)

   st.markdown("---")

   for a in alerts:
       color = '#e74c3c' if a['risk']=='Critical' else '#e67e22'
       st.markdown(f"""
       <div style="background:white;border-radius:12px;padding:16px;
                   margin-bottom:12px;border-left:5px solid {color};
                   box-shadow:0 2px 8px rgba(0,0,0,0.08);">
           <div style="display:flex;justify-content:space-between;">
               <span style="font-weight:700;color:#2D2B55;">{a['id']} — {a['pilgrim']}</span>
               <span style="color:{color};font-weight:700;">{a['risk']}</span>
           </div>
           <div style="font-size:0.83rem;color:#6c757d;margin-top:6px;">
               📍 {a['zone']} &nbsp;|&nbsp;
               🌡️ {a['temp']}°C &nbsp;|&nbsp;
               ❤️ {a['hr']} bpm &nbsp;|&nbsp;
               🕐 {a['time']}
           </div>
       </div>""", unsafe_allow_html=True)

   st.markdown("---")
   st.subheader("📊 Alerts by Zone")
   zone_alerts = {}
   for a in alerts:
       zone_alerts[a['zone']] = zone_alerts.get(a['zone'],0) + 1
   fig, ax = plt.subplots(figsize=(8,3))
   fig.patch.set_facecolor('#f8f6ff')
   ax.set_facecolor('#f8f6ff')
   ax.bar(zone_alerts.keys(), zone_alerts.values(), color='#e74c3c', alpha=0.8)
   ax.set_ylabel('Alert Count')
   ax.grid(axis='y', alpha=0.3)
   for i,(k,v) in enumerate(zone_alerts.items()):
       ax.text(i, v+0.05, str(v), ha='center', fontsize=11, fontweight='600')
   st.pyplot(fig)
   plt.close()

# ════════════════════════════════════════════════════
# PAGE 7 — MEDICAL RECORDS
# ════════════════════════════════════════════════════
elif page == "🏥 Medical Records":
   st.title("🏥 Medical Records")

   records = [
       {'id':'MR-001','pilgrim':'HV-03421','diagnosis':'Heat Exhaustion','zone':'Arafat',  'status':'Admitted', 'time':'10:32 AM'},
       {'id':'MR-002','pilgrim':'HV-07823','diagnosis':'Dehydration',    'zone':'Jamarat', 'status':'Treated',  'time':'10:28 AM'},
       {'id':'MR-003','pilgrim':'HV-01245','diagnosis':'Heatstroke',     'zone':'Mina',    'status':'Critical', 'time':'10:15 AM'},
       {'id':'MR-004','pilgrim':'HV-05632','diagnosis':'Syncope',        'zone':'Makkah',  'status':'Stable',   'time':'10:05 AM'},
       {'id':'MR-005','pilgrim':'HV-09871','diagnosis':'Heatstroke',     'zone':'Arafat',  'status':'Critical', 'time':'09:58 AM'},
   ]

   status_counts = {}
   for r in records:
       status_counts[r['status']] = status_counts.get(r['status'],0) + 1

   c1,c2,c3,c4 = st.columns(4)
   for col,label,key,color in [
       (c1,'Critical', 'Critical','#e74c3c'),
       (c2,'Admitted', 'Admitted','#e67e22'),
       (c3,'Stable',   'Stable',  '#c9a84c'),
       (c4,'Treated',  'Treated', '#2ecc71'),
   ]:
       with col:
           st.markdown(f"""<div class="metric-card">
               <div class="metric-val" style="color:{color}">{status_counts.get(key,0)}</div>
               <div class="metric-label">{label}</div>
           </div>""", unsafe_allow_html=True)

   st.markdown("---")

   for r in records:
       color = {'Critical':'#e74c3c','Admitted':'#e67e22',
                'Stable':'#c9a84c','Treated':'#2ecc71'}.get(r['status'],'#2D2B55')
       st.markdown(f"""
       <div style="background:white;border-radius:12px;padding:16px;
                   margin-bottom:10px;border-left:5px solid {color};
                   box-shadow:0 2px 8px rgba(0,0,0,0.08);">
           <div style="display:flex;justify-content:space-between;">
               <span style="font-weight:700;color:#2D2B55;">{r['id']} — {r['pilgrim']}</span>
               <span style="color:{color};font-weight:700;">{r['status']}</span>
           </div>
           <div style="font-size:0.83rem;color:#6c757d;margin-top:6px;">
               🏥 {r['diagnosis']} &nbsp;|&nbsp;
               📍 {r['zone']} &nbsp;|&nbsp;
               🕐 {r['time']}
           </div>
       </div>""", unsafe_allow_html=True)

   st.markdown("---")
   st.subheader("📊 Diagnosis Distribution")
   diag_counts = {}
   for r in records:
       diag_counts[r['diagnosis']] = diag_counts.get(r['diagnosis'],0) + 1
   fig, ax = plt.subplots(figsize=(7,3))
   fig.patch.set_facecolor('#f8f6ff')
   ax.set_facecolor('#f8f6ff')
   ax.bar(diag_counts.keys(), diag_counts.values(),
          color=['#e74c3c','#e67e22','#c9a84c','#2ecc71'], alpha=0.85)
   ax.set_ylabel('Cases')
   ax.tick_params(axis='x', rotation=15)
   ax.grid(axis='y', alpha=0.3)
   st.pyplot(fig)
   plt.close()

# ════════════════════════════════════════════════════
# PAGE 8 — HARDWARE STATUS
# ════════════════════════════════════════════════════
elif page == "🔧 Hardware Status":
   st.title("🔧 IoT Hardware Status")

   devices = [
       {'id':'ESP-001','zone':'Arafat',    'status':'Online', 'battery':78,'temp':46.2,'ping':'2s ago'},
       {'id':'ESP-002','zone':'Jamarat',   'status':'Online', 'battery':65,'temp':45.1,'ping':'3s ago'},
       {'id':'ESP-003','zone':'Mina',      'status':'Online', 'battery':91,'temp':44.3,'ping':'1s ago'},
       {'id':'ESP-004','zone':'Makkah',    'status':'Online', 'battery':54,'temp':43.0,'ping':'4s ago'},
       {'id':'ESP-005','zone':'Safa-Marwa','status':'Online', 'battery':88,'temp':28.1,'ping':'2s ago'},
       {'id':'ESP-006','zone':'Madinah',   'status':'Offline','battery':12,'temp':40.5,'ping':'5m ago'},
       {'id':'ESP-007','zone':'Muzdalifah','status':'Online', 'battery':73,'temp':38.2,'ping':'3s ago'},
   ]

   online  = sum(1 for d in devices if d['status']=='Online')
   offline = sum(1 for d in devices if d['status']=='Offline')
   avg_bat = sum(d['battery'] for d in devices)/len(devices)

   c1,c2,c3 = st.columns(3)
   with c1:
       st.markdown(f"""<div class="metric-card">
           <div class="metric-val" style="color:#2ecc71">{online}</div>
           <div class="metric-label">Online Devices</div>
       </div>""", unsafe_allow_html=True)
   with c2:
       st.markdown(f"""<div class="metric-card">
           <div class="metric-val" style="color:#e74c3c">{offline}</div>
           <div class="metric-label">Offline Devices</div>
       </div>""", unsafe_allow_html=True)
   with c3:
       st.markdown(f"""<div class="metric-card">
           <div class="metric-val" style="color:#c9a84c">{avg_bat:.0f}%</div>
           <div class="metric-label">Avg Battery</div>
       </div>""", unsafe_allow_html=True)

   st.markdown("---")

   cols = st.columns(3)
   for i,d in enumerate(devices):
       status_color = '#2ecc71' if d['status']=='Online' else '#e74c3c'
       with cols[i%3]:
           st.markdown(f"""
           <div class="metric-card" style="border-top:3px solid {status_color};">
               <div style="font-weight:700;color:#2D2B55;">{d['id']}</div>
               <div style="font-size:0.78rem;color:#6c757d;">📍 {d['zone']}</div>
               <div style="margin:6px 0;">
                   <span style="color:{status_color};font-weight:600;font-size:0.82rem;">● {d['status']}</span>
               </div>
               <div style="font-size:0.82rem;color:#444;">
                   🔋 {d['battery']}% &nbsp;|&nbsp; 🌡️ {d['temp']}°C<br>
                   🕐 {d['ping']}
               </div>
           </div>""", unsafe_allow_html=True)

   st.markdown("---")
   st.subheader("🔋 Battery Levels")
   fig, ax = plt.subplots(figsize=(10,3))
   fig.patch.set_facecolor('#f8f6ff')
   ax.set_facecolor('#f8f6ff')
   bat_colors = ['#e74c3c' if d['battery']<20 else
                 '#e67e22' if d['battery']<50 else '#2ecc71' for d in devices]
   ax.bar([d['id'] for d in devices], [d['battery'] for d in devices],
          color=bat_colors, alpha=0.85)
   ax.set_ylabel('Battery %')
   ax.set_ylim(0,110)
   ax.axhline(y=20, color='#e74c3c', linestyle='--', alpha=0.5, label='Critical (20%)')
   ax.axhline(y=50, color='#e67e22', linestyle='--', alpha=0.5, label='Low (50%)')
   ax.legend(fontsize=8, framealpha=0)
   ax.grid(axis='y', alpha=0.3)
   for i,d in enumerate(devices):
       ax.text(i, d['battery']+1, f"{d['battery']}%",
               ha='center', fontsize=9, fontweight='600')
   st.pyplot(fig)
   plt.close()

# ════════════════════════════════════════════════════
# PAGE 9 — CAMP MANAGEMENT
# ════════════════════════════════════════════════════
elif page == "🏕️ Camp Management":
   st.title("🏕 Camp Management")

   camps = [
       {'id':'C-01','name':'Camp Alpha','zone':'Mina',      'capacity':500,'occupied':423,'medical':True},
       {'id':'C-02','name':'Camp Beta', 'zone':'Arafat',    'capacity':400,'occupied':398,'medical':True},
       {'id':'C-03','name':'Camp Gamma','zone':'Makkah',    'capacity':600,'occupied':512,'medical':False},
       {'id':'C-04','name':'Camp Delta','zone':'Madinah',   'capacity':300,'occupied':287,'medical':True},
       {'id':'C-05','name':'Camp Zeta', 'zone':'Muzdalifah','capacity':450,'occupied':401,'medical':False},
   ]

   total_cap = sum(c['capacity'] for c in camps)
   total_occ = sum(c['occupied'] for c in camps)
   med_camps = sum(1 for c in camps if c['medical'])
   overall   = (total_occ/total_cap)*100

   c1,c2,c3 = st.columns(3)
   with c1:
       st.markdown(f"""<div class="metric-card">
           <div class="metric-val" style="color:#2D2B55">{total_occ:,}/{total_cap:,}</div>
           <div class="metric-label">Total Occupancy</div>
       </div>""", unsafe_allow_html=True)
   with c2:
       st.markdown(f"""<div class="metric-card">
           <div class="metric-val" style="color:#2ecc71">{med_camps}</div>
           <div class="metric-label">Medical Camps</div>
       </div>""", unsafe_allow_html=True)
   with c3:
       st.markdown(f"""<div class="metric-card">
           <div class="metric-val" style="color:#e67e22">{overall:.1f}%</div>
           <div class="metric-label">Capacity Used</div>
       </div>""", unsafe_allow_html=True)

   st.markdown("---")

   for c in camps:
       pct   = (c['occupied']/c['capacity'])*100
       color = '#e74c3c' if pct>90 else '#e67e22' if pct>70 else '#2ecc71'
       st.markdown(f"""
       <div style="background:white;border-radius:12px;padding:16px;
                   margin-bottom:10px;border-left:5px solid {color};
                   box-shadow:0 2px 8px rgba(0,0,0,0.08);">
           <div style="display:flex;justify-content:space-between;">
               <span style="font-weight:700;color:#2D2B55;">{c['name']} ({c['id']})</span>
               <span style="font-size:0.82rem;color:#6c757d;">
                   📍 {c['zone']} {'| 🏥 Medical' if c['medical'] else ''}
               </span>
           </div>
           <div style="font-size:0.85rem;color:#444;margin:6px 0;">
               {c['occupied']}/{c['capacity']} pilgrims — {pct:.1f}% full
           </div>
       </div>""", unsafe_allow_html=True)
       st.progress(pct/100)

   st.markdown("---")
   st.subheader("📊 Camp Occupancy")
   fig, ax = plt.subplots(figsize=(10,4))
   fig.patch.set_facecolor('#f8f6ff')
   ax.set_facecolor('#f8f6ff')
   x = range(len(camps))
   ax.bar([i-0.2 for i in x],[c['capacity'] for c in camps],
          0.4, label='Capacity', color='#DBD4FF', alpha=0.85)
   ax.bar([i+0.2 for i in x],[c['occupied'] for c in camps],
          0.4, label='Occupied', color='#2D2B55', alpha=0.85)
   ax.set_xticks(list(x))
   ax.set_xticklabels([c['name'] for c in camps])
   ax.set_ylabel('Pilgrims')
   ax.legend(framealpha=0)
   ax.grid(axis='y', alpha=0.3)
   st.pyplot(fig)
   plt.close()

# ════════════════════════════════════════════════════
# PAGE 10 — PILGRIM REGISTRY
# ════════════════════════════════════════════════════
elif page == "👥 Pilgrim Registry":
   st.title("👥 Pilgrim Registry")

   random.seed(42)
   origins = ['South Asian','Southeast Asian','African','GCC Arab','Western','Central Asian']
   zones   = ['Arafat','Jamarat','Makkah','Madinah','Safa-Marwa','Mina','Muzdalifah']

   pilgrims_data = []
   for i in range(1, 101):
       risk = random.choice([0,0,0,1,1,2,3])
       pilgrims_data.append({
           'ID':       f'HV-{i:05d}',
           'Age':      random.randint(25,80),
           'Origin':   random.choice(origins),
           'Type':     random.choice(['Hajj','Umrah']),
           'Zone':     random.choice(zones),
           'Temp(°C)': round(random.uniform(37.0,41.5),1),
           'HR(bpm)':  random.randint(72,160),
           'Risk':     RISK_LABELS[risk],
       })
   pilgrims_df = pd.DataFrame(pilgrims_data)

   col1,col2,col3 = st.columns(3)
   with col1:
       risk_filter = st.selectbox("Risk Level",["All","Low","Medium","High","Critical"])
   with col2:
       type_filter = st.selectbox("Type",["All","Hajj","Umrah"])
   with col3:
       zone_filter = st.selectbox("Zone",["All"]+zones)

   filtered = pilgrims_df.copy()
   if risk_filter != "All": filtered = filtered[filtered['Risk']==risk_filter]
   if type_filter != "All": filtered = filtered[filtered['Type']==type_filter]
   if zone_filter != "All": filtered = filtered[filtered['Zone']==zone_filter]

   st.markdown(f"**Showing {len(filtered)} records**")
   st.dataframe(filtered, use_container_width=True, hide_index=True)

   st.markdown("---")
   st.subheader("📊 Risk Distribution in Registry")
   risk_counts = pilgrims_df['Risk'].value_counts()
   fig, ax = plt.subplots(figsize=(8,3))
   fig.patch.set_facecolor('#f8f6ff')
   ax.set_facecolor('#f8f6ff')
   colors_map = {'Low':'#2ecc71','Medium':'#c9a84c','High':'#e67e22','Critical':'#e74c3c'}
   ax.bar(risk_counts.index,
          risk_counts.values,
          color=[colors_map.get(r,'#2D2B55') for r in risk_counts.index],
          alpha=0.85)
   ax.set_ylabel('Count')
   ax.grid(axis='y', alpha=0.3)
   for i,(k,v) in enumerate(risk_counts.items()):
       ax.text(i, v+0.3, str(v), ha='center', fontsize=11, fontweight='600')
   st.pyplot(fig)
   plt.close()

# ════════════════════════════════════════════════════
# PAGE 11 — ABOUT
# ════════════════════════════════════════════════════
elif page == "ℹ️ About":
   st.title("ℹ️ About HaramainVitals-ERP")

   col1,col2 = st.columns([2,1])

   with col1:
       st.markdown("""
       <div style="background:white;border-radius:14px;padding:24px;
                   box-shadow:0 2px 12px rgba(45,43,85,0.08);margin-bottom:16px;">
           <h4 style="color:#2D2B55;">🕋 HaramainVitals-ERP</h4>
           <p style="color:#6c757d;font-size:0.9rem;">
               An AI-powered heatstroke prevention and ERP management system
               for Hajj & Umrah pilgrims. Combines IoT wearable technology
               with Machine Learning to predict and prevent heatstroke across
               7 sacred zones in Saudi Arabia. Aligned with Saudi Vision 2030.
           </p>
       </div>""", unsafe_allow_html=True)

       col_a,col_b = st.columns(2)
       with col_a:
           st.markdown("""
           <div style="background:white;border-radius:14px;padding:20px;
                       box-shadow:0 2px 12px rgba(45,43,85,0.08);">
               <h6 style="color:#2D2B55;">🤖 ML Model</h6>
               <ul style="font-size:0.85rem;color:#6c757d;padding-left:16px;">
                   <li>Algorithm: XGBoost</li>
                   <li>Accuracy: 90%</li>
                   <li>F1 Score: 0.8993</li>
                   <li>Critical Precision: 0.96</li>
                   <li>Training Records: 10,000</li>
                   <li>Total Features: 62</li>
               </ul>
           </div>""", unsafe_allow_html=True)

       with col_b:
           st.markdown("""
           <div style="background:white;border-radius:14px;padding:20px;
                       box-shadow:0 2px 12px rgba(45,43,85,0.08);">
               <h6 style="color:#2D2B55;">⌚ IoT Hardware</h6>
               <ul style="font-size:0.85rem;color:#6c757d;padding-left:16px;">
                   <li>ESP32 DevKit v1</li>
                   <li>MAX30102 (HR+SpO2)</li>
                   <li>DS18B20 (Skin Temp)</li>
                   <li>DHT22 (Ambient)</li>
                   <li>MPU6050 (Activity)</li>
                   <li>OLED + RGB LED</li>
               </ul>
           </div>""", unsafe_allow_html=True)

       st.markdown("---")
       st.subheader("📓 Notebooks")
       for nb,desc in [
           ("00_dataset_generation","10,000 synthetic records, 54 features"),
           ("01_EDA",               "6 visualizations + key insights"),
           ("02_feature_engineering","9 engineered features, 62 total"),
           ("03_ml_model",          "XGBoost 90% accuracy"),
           ("04_risk_analysis",     "Zone + age + probability analysis"),
       ]:
           st.markdown(f"""
           <div style="background:#f8f6ff;border-radius:8px;
                       padding:10px 14px;margin-bottom:8px;">
               <span style="font-weight:600;color:#2D2B55;">{nb}.ipynb</span>
               <span style="font-size:0.78rem;color:#6c757d;margin-left:10px;">{desc}</span>
           </div>""", unsafe_allow_html=True)

   with col2:
       st.markdown("""
       <div style="background:white;border-radius:14px;padding:24px;
                   text-align:center;box-shadow:0 2px 12px rgba(45,43,85,0.08);">
           <div style="font-size:3rem;">👨‍💻</div>
           <h6 style="color:#2D2B55;font-weight:700;margin-top:12px;">Developer</h6>
           <p style="font-size:0.85rem;color:#6c757d;">
               Mohammad Saad Nanawala<br>
               B.E. Computer Engineering<br>
               GEC Gandhinagar (GTU)
           </p>
           <hr style="border-color:#f0eeff;">
           <div style="font-size:0.82rem;color:#6c757d;text-align:left;line-height:2;">
               🎯 Target: KAUST / KFUPM<br>
               📚 MTech AI/Data Science<br>
               🌍 Saudi Vision 2030<br>
               📊 CGPA: 8.78<br>
               🕋 Domain: Hajj & Umrah
           </div>
       </div>""", unsafe_allow_html=True)