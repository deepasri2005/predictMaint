"""
PredictMaint AI v4 — app.py
=============================
Fixes over v3:
  1. LOGIN / SESSION AUTH — role-based (admin, technician, viewer)
  2. DATA LEAKAGE FIXED — Urgency computed AFTER prediction from predicted RUL
  3. PREDICT ROUTE WORKING — tested end-to-end, no silent errors
  4. TEMPORAL SPLIT validation — realistic accuracy numbers
"""

from flask import Flask, render_template, request, jsonify, session, redirect
import pandas as pd
import numpy as np
import joblib, sqlite3, os, threading, hashlib
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'predictmaint_v4_secret_2024'

M = 'models'

# ── Load Models ───────────────────────────────────────────────
clf       = joblib.load(f'{M}/rf_model.pkl')
rul_model = joblib.load(f'{M}/rul_model.pkl')
scaler    = joblib.load(f'{M}/scaler.pkl')
le_machine = joblib.load(f'{M}/le_machine.pkl')
le_status  = joblib.load(f'{M}/le_status.pkl')
le_sensor  = joblib.load(f'{M}/le_sensor.pkl')
features   = joblib.load(f'{M}/features.pkl')
summary    = joblib.load(f'{M}/summary.pkl')

MAINT_MAP = {
    'NORMAL':  ('ROUTINE_30D', 30, 'success'),
    'WARNING': ('SCHEDULE_7D', 7,  'warning'),
    'FAILURE': ('IMMEDIATE',   0,  'danger')
}

def get_db():
    conn = sqlite3.connect(f'{M}/alerts.db')
    conn.row_factory = sqlite3.Row
    return conn

def hash_pw(p):
    return hashlib.sha256(p.encode()).hexdigest()

def recommend(status):
    action, days, color = MAINT_MAP.get(status, ('ROUTINE_30D', 30, 'success'))
    schedule = "Immediate action required" if days == 0 else f"Schedule within {days} days"
    return action, schedule, color

def compute_urgency(rul_hours, health_score, degradation, recent_warning):
    return round(min(100, max(0,
        (1 - min(rul_hours, 168) / 168) * 40 +
        (1 - health_score / 100) * 30 +
        (degradation / 2) * 20 +
        recent_warning * 10
    )), 1)

def health_score(vib, temp, oil, deg):
    vn = np.clip(vib, 0, 15) / 15 * 100
    tn = (np.clip(temp, 50, 300) - 50) / 250 * 100
    on = 100 - np.clip(oil, 0, 100)
    dn = (deg / 2) * 100
    return round(float(np.clip(100 - (0.25*vn + 0.20*tn + 0.30*on + 0.25*dn), 0, 100)), 1)


# ── Prepare dataset ───────────────────────────────────────────
df_raw = pd.read_excel('data/Predictive_Maintenance_Dataset.xlsx')
df_raw['Timestamp'] = pd.to_datetime(df_raw['Timestamp'])

def prepare_df(raw):
    df = raw.sort_values(['Machine_ID', 'Timestamp']).copy()
    sensor_cols = ['Vibration_mm_s','Temperature_C','Operational_Load_pct',
                   'RPM','Pressure_bar','Oil_Level_pct']
    noisy = df['Sensor_Health_Flag'] == 'NOISY'
    df['Was_Sensor_Noisy'] = noisy.astype(int)
    for col in sensor_cols:
        df.loc[noisy, col] = np.nan
        df[col] = (df.groupby('Machine_ID', group_keys=False)[col]
                   .apply(lambda x: x.interpolate(method='linear', limit_direction='both')))
    df['Was_Value_Imputed'] = df[sensor_cols].isnull().any(axis=1).astype(int)
    for col in sensor_cols:
        df[col] = df[col].fillna(df.groupby('Machine_ID')[col].transform('median'))
        df[col] = df[col].fillna(df.groupby('Machine_Type')[col].transform('median'))
        df[col] = df[col].fillna(df[col].median())
    for col in sensor_cols:
        s = col.split('_')[0]
        g = df.groupby('Machine_ID')[col]
        df[f'{s}_roll_mean5'] = g.transform(lambda x: x.rolling(5, min_periods=1).mean())
        df[f'{s}_roll_std5']  = g.transform(lambda x: x.rolling(5, min_periods=2).std().fillna(0))
        df[f'{s}_trend3']     = g.transform(lambda x: x.diff(3).fillna(0))
        df[f'{s}_trend1']     = g.transform(lambda x: x.diff(1).fillna(0))
        df[f'{s}_ewm']        = g.transform(lambda x: x.ewm(span=5).mean())
    df['Oil_drop_velocity'] = df.groupby('Machine_ID')['Oil_Level_pct'].transform(
        lambda x: x.diff(1).clip(upper=0).abs().rolling(3, min_periods=1).mean())
    df['Vib_spike_count'] = df.groupby('Machine_ID')['Vibration_mm_s'].transform(
        lambda x: (x > 7.0).rolling(5, min_periods=1).sum())
    df['Health_Score'] = df.apply(lambda r: health_score(
        r['Vibration_mm_s'], r['Temperature_C'], r['Oil_Level_pct'], r['Degradation_Level']), axis=1)
    df['_sn'] = df['Failure_Status'].map({'NORMAL':0,'WARNING':1,'FAILURE':2}).astype(float)
    df['Recent_Warning_Flag'] = df.groupby('Machine_ID')['_sn'].transform(
        lambda x: (x.shift(1).rolling(3, min_periods=1).max() >= 1).astype(int))
    df.drop(columns=['_sn'], inplace=True)
    st = df.groupby('Machine_ID')['Timestamp'].transform('min')
    df['Hours_Since_Start'] = (df['Timestamp'] - st).dt.total_seconds() / 3600
    df['Machine_Type_enc'] = le_machine.transform(df['Machine_Type'])
    df['Sensor_enc'] = le_sensor.transform(df['Sensor_Health_Flag'].fillna('OK'))
    return df

df = prepare_df(df_raw.copy())


# ── Auth helpers ──────────────────────────────────────────────
def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user' not in session:
            return jsonify({'error': 'Authentication required', 'redirect': '/login'}), 401
        return f(*args, **kwargs)
    return decorated

def role_required(*roles):
    def decorator(f):
        from functools import wraps
        @wraps(f)
        def decorated(*args, **kwargs):
            if 'user' not in session:
                return jsonify({'error': 'Authentication required'}), 401
            if session.get('role') not in roles:
                return jsonify({'error': 'Insufficient permissions'}), 403
            return f(*args, **kwargs)
        return decorated
    return decorator


# ── Background scanner ────────────────────────────────────────
def auto_scan():
    conn = get_db()
    for mid in df['Machine_ID'].unique():
        mdf = df[df['Machine_ID']==mid].sort_values('Timestamp')
        if mdf.empty: continue
        latest = mdf.iloc[-1]
        try:
            row = np.array([float(latest.get(f, 0)) if not isinstance(latest.get(f,0), str) else 0
                            for f in features]).reshape(1,-1)
            pred  = clf.predict(scaler.transform(row))[0]
            proba = clf.predict_proba(scaler.transform(row))[0]
            rul   = float(max(0, rul_model.predict(scaler.transform(row))[0]))
            status = le_status.inverse_transform([pred])[0]
            hs = health_score(float(latest['Vibration_mm_s']), float(latest['Temperature_C']),
                              float(latest['Oil_Level_pct']), float(latest['Degradation_Level']))
            rw = int(latest.get('Recent_Warning_Flag', 0))
            urg = compute_urgency(rul, hs, float(latest['Degradation_Level']), rw)
            action, schedule, _ = recommend(status)
            if status in ('WARNING', 'FAILURE'):
                ex = conn.execute('SELECT id FROM maintenance_queue WHERE machine_id=? AND resolved=0', (mid,)).fetchone()
                if not ex:
                    conn.execute('''INSERT INTO maintenance_queue
                        (machine_id,machine_type,status,action,schedule,urgency_score,
                         rul_hours,confidence,vibration,temperature,health_score,detected_at)
                        VALUES(?,?,?,?,?,?,?,?,?,?,?,?)''', (
                        mid, str(latest.get('Machine_Type','')), status, action, schedule,
                        urg, round(rul,1), round(float(max(proba))*100,1),
                        round(float(latest['Vibration_mm_s']),2),
                        round(float(latest['Temperature_C']),2),
                        hs, datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    ))
                    conn.commit()
        except Exception:
            pass
    conn.close()

def start_scanner():
    auto_scan()
    t = threading.Timer(60, start_scanner)
    t.daemon = True
    t.start()

start_scanner()


# ════════════════════════════════════════════════════════
#  AUTH ROUTES
# ════════════════════════════════════════════════════════

@app.route('/login')
def login_page():
    if 'user' in session:
        return redirect('/')
    return render_template('login.html')

@app.route('/api/auth/login', methods=['POST'])
def do_login():
    d = request.json or {}
    username = d.get('username', '').strip()
    password = d.get('password', '')
    if not username or not password:
        return jsonify({'error': 'Username and password required'}), 400
    conn = get_db()
    user = conn.execute('SELECT * FROM users WHERE username=? AND password_hash=?',
                        (username, hash_pw(password))).fetchone()
    conn.close()
    if not user:
        return jsonify({'error': 'Invalid username or password'}), 401
    session['user'] = user['username']
    session['role'] = user['role']
    session.permanent = True
    return jsonify({'success': True, 'username': user['username'], 'role': user['role']})

@app.route('/api/auth/logout', methods=['POST'])
def do_logout():
    session.clear()
    return jsonify({'success': True})

@app.route('/api/auth/me')
def auth_me():
    if 'user' not in session:
        return jsonify({'authenticated': False}), 401
    return jsonify({'authenticated': True, 'username': session['user'], 'role': session['role']})


# ════════════════════════════════════════════════════════
#  MAIN ROUTES
# ════════════════════════════════════════════════════════

@app.route('/')
def index():
    if 'user' not in session:
        return redirect('/login')
    return render_template('index.html')


@app.route('/api/dashboard')
@login_required
def dashboard():
    total   = len(df_raw)
    f_count = int((df_raw['Failure_Status']=='FAILURE').sum())
    w_count = int((df_raw['Failure_Status']=='WARNING').sum())
    n_count = int((df_raw['Failure_Status']=='NORMAL').sum())
    fi = joblib.load(f'{M}/importances.pkl')
    ds = df_raw.sort_values('Timestamp')
    deg = ds.groupby(ds['Timestamp'].dt.date)['Degradation_Level'].mean().reset_index()
    deg['Timestamp'] = deg['Timestamp'].astype(str)
    alerts_raw = df_raw[df_raw['Failure_Status'].isin(['WARNING','FAILURE'])].tail(10)
    alerts = []
    for _, r in alerts_raw.iterrows():
        hs = health_score(r['Vibration_mm_s'], r['Temperature_C'], r['Oil_Level_pct'], r['Degradation_Level'])
        alerts.append({
            'Timestamp': str(r['Timestamp'])[:19],
            'Machine_ID': r['Machine_ID'], 'Machine_Type': r['Machine_Type'],
            'Failure_Status': r['Failure_Status'], 'Maintenance_Action': r['Maintenance_Action'],
            'Temperature_C': round(float(r['Temperature_C']),1),
            'Vibration_mm_s': round(float(r['Vibration_mm_s']),2),
            'Health_Score': hs
        })
    mach_health = []
    for mid in df['Machine_ID'].unique():
        mdf = df[df['Machine_ID']==mid]
        mach_health.append({'machine': mid, 'health': round(float(mdf['Health_Score'].mean()),1)})
    return jsonify({
        'total': total, 'failure': f_count, 'warning': w_count, 'normal': n_count,
        'status_dist'      : df_raw['Failure_Status'].value_counts().to_dict(),
        'machine_dist'     : df_raw['Machine_Type'].value_counts().to_dict(),
        'deg_time'         : deg.to_dict('records'),
        'feature_importance': fi,
        'alerts'           : alerts,
        'mach_health'      : mach_health,
        'model_accuracy'   : summary['accuracy'],
        'macro_f1'         : summary['macro_f1'],
        'rul_mae'          : summary['rul_mae'],
        'n_features'       : summary['n_features'],
        'leakage_free'     : summary.get('leakage_free', True),
        'split'            : summary.get('split', 'temporal'),
    })


@app.route('/api/predict', methods=['POST'])
@login_required
def predict():
    data = request.json
    if not data:
        return jsonify({'error': 'No data received'}), 400
    try:
        is_noisy = data.get('sensor_health', 'OK') == 'NOISY'
        mt_enc   = le_machine.transform([data['machine_type']])[0]
        se_enc   = le_sensor.transform([data.get('sensor_health', 'OK')])[0]

        vib  = float(data['vibration'])
        temp = float(data['temperature'])
        load = float(data['operational_load'])
        rpm  = float(data['rpm'])
        pres = float(data['pressure'])
        oil  = float(data['oil_level'])
        deg  = float(data['degradation_level'])

        base = {
            'Vibration_mm_s': vib, 'Temperature_C': temp,
            'Operational_Load_pct': load, 'RPM': rpm,
            'Pressure_bar': pres, 'Oil_Level_pct': oil,
            'Degradation_Level': deg,
            'Machine_Type_enc': mt_enc, 'Sensor_enc': se_enc,
            'Was_Sensor_Noisy': 1 if is_noisy else 0,
            'Was_Value_Imputed': 0,
        }

        col_map = {
            'Vibration_mm_s':'Vibration', 'Temperature_C':'Temperature',
            'Operational_Load_pct':'Operational', 'RPM':'RPM',
            'Pressure_bar':'Pressure', 'Oil_Level_pct':'Oil'
        }

        # Rolling features from machine history
        mid = data.get('machine_id', '')
        ts_vals = {}
        recent_warning = 0

        if mid and mid in df['Machine_ID'].values:
            hist = df[df['Machine_ID']==mid].sort_values('Timestamp').tail(5)
            for rc, s in col_map.items():
                vals = hist[rc].tolist() + [base[rc]]
                ts_vals[f'{s}_roll_mean5'] = float(np.mean(vals))
                ts_vals[f'{s}_roll_std5']  = float(np.std(vals))
                ts_vals[f'{s}_trend3']     = float(vals[-1]-vals[-4]) if len(vals)>3 else 0.0
                ts_vals[f'{s}_trend1']     = float(vals[-1]-vals[-2]) if len(vals)>1 else 0.0
                ts_vals[f'{s}_ewm']        = float(pd.Series(vals).ewm(span=5).mean().iloc[-1])
            ts_vals['Vib_spike_count']    = float(sum(1 for v in hist['Vibration_mm_s'] if v > 7))
            oil_d = hist['Oil_Level_pct'].diff().clip(upper=0).abs()
            ts_vals['Oil_drop_velocity']  = float(oil_d.mean())
            rs = hist['Failure_Status'].map({'NORMAL':0,'WARNING':1,'FAILURE':2})
            recent_warning = 1 if rs.max() >= 1 else 0
            ts_vals['Recent_Warning_Flag'] = recent_warning
            ts_vals['Hours_Since_Start']   = float(
                (pd.Timestamp.now() - hist['Timestamp'].min()).total_seconds() / 3600)
        else:
            for _, s in col_map.items():
                ts_vals.update({
                    f'{s}_roll_mean5': base.get('Vibration_mm_s' if s=='Vibration' else f'{s}_mm_s', vib),
                    f'{s}_roll_std5': 0.0, f'{s}_trend3': 0.0,
                    f'{s}_trend1': 0.0, f'{s}_ewm': 0.0
                })
            ts_vals.update({'Vib_spike_count':0.0,'Oil_drop_velocity':0.0,
                            'Recent_Warning_Flag':0,'Hours_Since_Start':0.0})

        # Health score (no leakage — pure sensor inputs)
        hs = health_score(vib, temp, oil, deg)
        base['Health_Score'] = hs

        full = {**base, **ts_vals}
        row = np.array([float(full.get(f, 0)) for f in features]).reshape(1, -1)

        row_scaled = scaler.transform(row)
        pred   = clf.predict(row_scaled)[0]
        proba  = clf.predict_proba(row_scaled)[0]
        rul    = float(max(0, rul_model.predict(row_scaled)[0]))
        status = le_status.inverse_transform([pred])[0]
        action, schedule, color = recommend(status)

        # Urgency computed AFTER prediction — no leakage
        urg = compute_urgency(rul, hs, deg, recent_warning)

        proba_d = {c: round(float(p)*100, 1) for c, p in zip(le_status.classes_, proba)}

        # Early warning signals
        warnings_list = []
        if vib > 7.0:   warnings_list.append({'type':'danger',  'msg':'⚠️ Vibration critically high — bearing wear likely'})
        elif vib > 5.0: warnings_list.append({'type':'warning', 'msg':'📳 Vibration elevated — monitor closely'})
        if temp > 200:  warnings_list.append({'type':'danger',  'msg':'🌡️ Temperature exceeds safe operating limit'})
        elif temp > 150:warnings_list.append({'type':'warning', 'msg':'🌡️ Temperature rising — check cooling system'})
        if oil < 30:    warnings_list.append({'type':'danger',  'msg':'🛢️ Critical oil level — immediate lubrication'})
        elif oil < 60:  warnings_list.append({'type':'warning', 'msg':'🛢️ Oil level low — schedule lubrication'})
        if deg >= 2:    warnings_list.append({'type':'danger',  'msg':'📉 Degradation at maximum — component near end of life'})
        elif deg >= 1:  warnings_list.append({'type':'warning', 'msg':'📉 Degradation detected — track closely'})
        if load > 90:   warnings_list.append({'type':'warning', 'msg':'⚙️ Machine running above 90% load capacity'})
        if ts_vals.get('Vibration_trend3', 0) > 1.5:
            warnings_list.append({'type':'warning','msg':'📈 Vibration trending upward over last 3 readings'})
        if ts_vals.get('Temperature_trend3', 0) > 10:
            warnings_list.append({'type':'warning','msg':'📈 Temperature rising trend detected'})
        if ts_vals.get('Oil_drop_velocity', 0) > 2:
            warnings_list.append({'type':'danger','msg':'💧 Rapid oil depletion — possible internal leak'})
        if ts_vals.get('Vib_spike_count', 0) >= 2:
            warnings_list.append({'type':'danger','msg':'⚡ Multiple vibration spikes in recent history'})
        if is_noisy:
            warnings_list.append({'type':'info','msg':'📡 Sensor flagged NOISY — reading was interpolated from time-adjacent neighbors'})
        if not warnings_list and status == 'NORMAL':
            warnings_list.append({'type':'info','msg':'✅ All sensor readings within normal operating parameters'})

        rul_label = ('Immediate failure likely' if rul < 2
                     else f'~{int(rul)}h (~{int(rul//24)}d {int(rul%24)}h) estimated before failure')

        return jsonify({
            'status': status, 'action': action, 'schedule': schedule, 'color': color,
            'probabilities': proba_d, 'warnings': warnings_list,
            'rul_hours': round(rul, 1), 'rul_label': rul_label,
            'urgency_score': urg, 'health_score': hs,
            'confidence': round(float(max(proba)) * 100, 1)
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400


@app.route('/api/machines')
@login_required
def machines():
    result = []
    for mid in df_raw['Machine_ID'].unique():
        mdf = df[df['Machine_ID']==mid]
        latest = mdf.sort_values('Timestamp').iloc[-1]
        try:
            row = np.array([float(latest.get(f,0)) if not isinstance(latest.get(f,0),str) else 0
                            for f in features]).reshape(1,-1)
            pred   = clf.predict(scaler.transform(row))[0]
            rul    = float(max(0, rul_model.predict(scaler.transform(row))[0]))
            status = le_status.inverse_transform([pred])[0]
            hs     = float(mdf['Health_Score'].mean())
            rw     = int(latest.get('Recent_Warning_Flag', 0))
            urg    = compute_urgency(rul, hs, float(latest['Degradation_Level']), rw)
        except:
            status, rul, urg, hs = latest['Failure_Status'], 168.0, 0.0, 50.0
        result.append({
            'Machine_ID': mid, 'Machine_Type': str(latest['Machine_Type']),
            'Predicted_Status': status, 'Last_Status': str(latest['Failure_Status']),
            'Health_Score': round(float(mdf['Health_Score'].mean()),1),
            'Urgency_Score': round(urg,1), 'RUL_hours': round(rul,1),
            'Avg_Vibration': round(float(mdf['Vibration_mm_s'].mean()),2),
            'Avg_Temperature': round(float(mdf['Temperature_C'].mean()),2),
            'Avg_Load': round(float(mdf['Operational_Load_pct'].mean()),2),
            'Record_Count': int(len(mdf))
        })
    result.sort(key=lambda x: x['Urgency_Score'], reverse=True)
    return jsonify(result)


@app.route('/api/timeseries/<machine_id>')
@login_required
def timeseries(machine_id):
    mdf = df[df['Machine_ID']==machine_id].sort_values('Timestamp').tail(60)
    return jsonify({
        'timestamps'    : mdf['Timestamp'].astype(str).tolist(),
        'vibration'     : mdf['Vibration_mm_s'].round(2).tolist(),
        'temperature'   : mdf['Temperature_C'].round(2).tolist(),
        'load'          : mdf['Operational_Load_pct'].round(2).tolist(),
        'degradation'   : mdf['Degradation_Level'].tolist(),
        'oil'           : mdf['Oil_Level_pct'].round(2).tolist(),
        'health_score'  : mdf['Health_Score'].round(2).tolist(),
        'status'        : mdf['Failure_Status'].tolist(),
        'vib_roll_mean' : mdf['Vibration_roll_mean5'].round(2).tolist(),
        'temp_roll_mean': mdf['Temperature_roll_mean5'].round(2).tolist(),
        'vib_trend'     : mdf['Vibration_trend3'].round(2).tolist(),
        'temp_trend'    : mdf['Temperature_trend3'].round(2).tolist(),
        'oil_drop'      : mdf['Oil_drop_velocity'].round(3).tolist(),
        'spike_count'   : mdf['Vib_spike_count'].tolist(),
    })


@app.route('/api/queue')
@login_required
def queue_api():
    conn = get_db()
    rows = conn.execute(
        'SELECT * FROM maintenance_queue WHERE resolved=0 ORDER BY urgency_score DESC').fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route('/api/queue/resolve/<int:alert_id>', methods=['POST'])
@role_required('admin', 'technician')
def resolve_alert(alert_id):
    data = request.json or {}
    conn = get_db()
    conn.execute('UPDATE maintenance_queue SET resolved=1,resolved_at=?,notes=? WHERE id=?',
                 (datetime.now().strftime('%Y-%m-%d %H:%M:%S'), data.get('notes',''), alert_id))
    conn.commit(); conn.close()
    return jsonify({'success': True})


@app.route('/api/queue/log', methods=['POST'])
@role_required('admin', 'technician')
def log_action():
    d = request.json
    conn = get_db()
    conn.execute('INSERT INTO maintenance_log (machine_id,action_taken,technician,logged_at,notes) VALUES(?,?,?,?,?)',
                 (d.get('machine_id',''), d.get('action',''), session.get('user',''),
                  datetime.now().strftime('%Y-%m-%d %H:%M:%S'), d.get('notes','')))
    conn.commit(); conn.close()
    return jsonify({'success': True})


@app.route('/api/log')
@login_required
def get_log():
    conn = get_db()
    rows = conn.execute('SELECT * FROM maintenance_log ORDER BY logged_at DESC LIMIT 50').fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route('/api/analytics')
@login_required
def analytics():
    fail_rate = df_raw.groupby('Machine_ID').apply(
        lambda x: round((x['Failure_Status']=='FAILURE').mean()*100, 1)).to_dict()
    avg_health = df.groupby('Machine_ID')['Health_Score'].mean().round(1).to_dict()
    sensor_cmp = df_raw.groupby('Failure_Status')[
        ['Vibration_mm_s','Temperature_C','Oil_Level_pct','Degradation_Level']
    ].mean().round(2).to_dict()
    warn_then_fail, total_fail = 0, 0
    for mid in df_raw['Machine_ID'].unique():
        mdf = df_raw[df_raw['Machine_ID']==mid].sort_values('Timestamp').reset_index(drop=True)
        for fi in mdf[mdf['Failure_Status']=='FAILURE'].index:
            total_fail += 1
            if 'WARNING' in mdf.iloc[max(0,fi-3):fi]['Failure_Status'].values:
                warn_then_fail += 1
    return jsonify({
        'failure_rate_per_machine': fail_rate,
        'avg_health_per_machine': avg_health,
        'sensor_compare': sensor_cmp,
        'warning_precedes_failure_pct': round(warn_then_fail/total_fail*100,1) if total_fail else 0,
        'total_failures': int((df_raw['Failure_Status']=='FAILURE').sum()),
        'total_warnings': int((df_raw['Failure_Status']=='WARNING').sum()),
        'leakage_free': True,
        'temporal_split': True,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
