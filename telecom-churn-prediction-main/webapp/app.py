import csv
import io
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask, Response, redirect, render_template,
    request, send_file, session, url_for
)
from werkzeug.security import check_password_hash, generate_password_hash

try:
    import psycopg2
    import psycopg2.extras
except ImportError:
    psycopg2 = None

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE_DIR = os.environ.get('BASE_DIR', REPO_ROOT)
WEB_DIR = os.path.join(BASE_DIR, 'webapp')

MODEL_PATH = os.path.join(BASE_DIR, 'models', 'churn_pipeline_model.pkl')
METRICS_PATH = os.path.join(BASE_DIR, 'models', 'evaluation_metrics.json')
DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'featured_churn_data.csv')
CLEANED_DATA_PATH = os.path.join(BASE_DIR, 'data', 'processed', 'cleaned_churn_data.csv')
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
DB_PATH = os.environ.get('SQLITE_PATH', os.path.join(WEB_DIR, 'churn_system.db'))
DATABASE_URL = os.environ.get('DATABASE_URL', '').strip()

USE_POSTGRES = bool(DATABASE_URL and DATABASE_URL.startswith(('postgres://', 'postgresql://')))
if USE_POSTGRES and psycopg2 is None:
    raise RuntimeError("DATABASE_URL is set to PostgreSQL, but psycopg2-binary is not installed.")

app = Flask(__name__, template_folder=os.path.join(WEB_DIR, 'templates'), static_folder=os.path.join(WEB_DIR, 'static'))
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'telecom-churn-capstone-secret-key')

VALID_USERS = {
    'admin': 'admin123',
    'analyst': 'analyst123',
}

DEFAULT_FEATURES = {
    'gender': 'Female',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 3,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'No',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 85.50,
    'TotalCharges': 256.50,
}


def _normalize_pg_url(url: str) -> str:
    return 'postgresql://' + url[len('postgres://'):] if url.startswith('postgres://') else url


def _sql(query: str) -> str:
    return query.replace('?', '%s') if USE_POSTGRES else query


@contextmanager
def get_db_connection(dict_rows: bool = False):
    if USE_POSTGRES:
        conn = psycopg2.connect(_normalize_pg_url(DATABASE_URL))
        try:
            if dict_rows:
                cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            else:
                cur = conn.cursor()
            yield conn, cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    else:
        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        conn = sqlite3.connect(DB_PATH)
        if dict_rows:
            conn.row_factory = sqlite3.Row
        try:
            cur = conn.cursor()
            yield conn, cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def init_db():
    with get_db_connection() as (_, cur):
        if USE_POSTGRES:
            cur.execute('''
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id SERIAL PRIMARY KEY,
                    timestamp TEXT,
                    username TEXT,
                    mode TEXT,
                    tenure INTEGER,
                    contract TEXT,
                    internet_service TEXT,
                    monthly_charges DOUBLE PRECISION,
                    total_charges DOUBLE PRECISION,
                    probability DOUBLE PRECISION,
                    prediction INTEGER,
                    risk_level TEXT
                )
            ''')
            cur.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id SERIAL PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL,
                    role TEXT DEFAULT 'analyst',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
        else:
            cur.execute('''
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    username TEXT,
                    mode TEXT,
                    tenure INTEGER,
                    contract TEXT,
                    internet_service TEXT,
                    monthly_charges REAL,
                    total_charges REAL,
                    probability REAL,
                    prediction INTEGER,
                    risk_level TEXT
                )
            ''')
            cur.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL,
                    role TEXT DEFAULT 'analyst',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            ''')

        cur.execute('SELECT COUNT(*) FROM users')
        count = cur.fetchone()[0]
        if count == 0:
            seed_users = [
                ('admin', generate_password_hash(os.environ.get('SEED_ADMIN_PASSWORD', 'admin123')), 'admin'),
                ('analyst', generate_password_hash(os.environ.get('SEED_ANALYST_PASSWORD', 'analyst123')), 'analyst'),
            ]
            for uname, pw_hash, role in seed_users:
                cur.execute(
                    _sql('INSERT INTO users (username, password, role) VALUES (?, ?, ?)'),
                    (uname, pw_hash, role)
                )


def verify_user_credentials(username: str, password: str) -> bool:
    u = (username or '').strip()
    p = (password or '').strip()
    if not u or not p:
        return False
    try:
        with get_db_connection() as (_, cur):
            cur.execute(_sql('SELECT password FROM users WHERE username = ?'), (u,))
            row = cur.fetchone()
            if row:
                stored = row[0] or ''
                if stored.startswith(('scrypt:', 'pbkdf2:')):
                    return check_password_hash(stored, p)
                return stored == p
    except Exception:
        pass
    return u in VALID_USERS and VALID_USERS[u] == p


def log_prediction(username, mode, row_dict, prob, pred):
    risk = 'High Risk' if prob >= 0.5 else ('Medium Risk' if prob >= 0.35 else 'Low Risk')
    with get_db_connection() as (_, cur):
        cur.execute(
            _sql('''
                INSERT INTO prediction_logs (
                    timestamp, username, mode, tenure, contract, internet_service,
                    monthly_charges, total_charges, probability, prediction, risk_level
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            '''),
            (
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                username,
                mode,
                int(float(row_dict.get('tenure', 0) or 0)),
                str(row_dict.get('Contract', 'N/A')),
                str(row_dict.get('InternetService', 'N/A')),
                float(row_dict.get('MonthlyCharges', 0.0) or 0.0),
                float(row_dict.get('TotalCharges', 0.0) or 0.0),
                float(prob),
                int(pred),
                risk,
            )
        )


def get_all_users():
    try:
        with get_db_connection() as (_, cur):
            cur.execute('SELECT username, role FROM users ORDER BY id ASC')
            rows = cur.fetchall()
            return [{'username': r[0], 'role': r[1]} for r in rows]
    except Exception:
        return [{'username': session.get('user', 'admin'), 'role': 'admin'}]


def add_system_user(new_username, new_password='changeme123', role='analyst'):
    clean_u = (new_username or '').strip()
    if not clean_u:
        return False, 'Username cannot be empty.'
    pw_hash = generate_password_hash(new_password or 'changeme123')
    clean_role = role or 'analyst'
    try:
        with get_db_connection() as (_, cur):
            cur.execute(
                _sql('INSERT INTO users (username, password, role) VALUES (?, ?, ?)'),
                (clean_u, pw_hash, clean_role)
            )
        return True, f"User '{clean_u}' added successfully."
    except Exception as e:
        msg = str(e).lower()
        if 'unique' in msg or 'duplicate' in msg:
            return False, f"User '{clean_u}' already exists."
        return False, str(e)


def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {
        'best_model': 'XGBoost',
        'roc_auc': 0.8448,
        'accuracy': 0.8041,
        'precision': 0.6580,
        'recall': 0.5428,
        'f1': 0.5949,
    }


def get_dataset_summary():
    total_customers = 7043
    churn_rate = 26.54
    avg_tenure = 32.37
    avg_monthly = 64.76
    src = DATA_PATH if os.path.exists(DATA_PATH) else CLEANED_DATA_PATH
    if os.path.exists(src):
        try:
            df = pd.read_csv(src)
            total_customers = len(df)
            if 'Churn_Flag' in df.columns:
                churn_rate = round(float(pd.to_numeric(df['Churn_Flag'], errors='coerce').fillna(0).mean()) * 100, 2)
            elif 'Churn' in df.columns:
                if df['Churn'].dtype == object:
                    churn_rate = round((df['Churn'].astype(str).str.lower() == 'yes').mean() * 100, 2)
                else:
                    churn_rate = round(float(df['Churn'].mean()) * 100, 2)
            if 'tenure' in df.columns:
                avg_tenure = round(float(pd.to_numeric(df['tenure'], errors='coerce').mean()), 2)
            if 'MonthlyCharges' in df.columns:
                avg_monthly = round(float(pd.to_numeric(df['MonthlyCharges'], errors='coerce').mean()), 2)
        except Exception:
            pass
    return {
        'total_customers': total_customers,
        'churn_rate': churn_rate,
        'avg_tenure': avg_tenure,
        'avg_monthly': avg_monthly,
    }


def add_engineered_columns(df_in: pd.DataFrame) -> pd.DataFrame:
    df_out = df_in.copy()
    tenure_num = pd.to_numeric(df_out.get('tenure', 0), errors='coerce').fillna(0.0)
    monthly_num = pd.to_numeric(df_out.get('MonthlyCharges', 0.0), errors='coerce').fillna(0.0)
    total_num = pd.to_numeric(df_out.get('TotalCharges', monthly_num * tenure_num), errors='coerce').fillna(monthly_num * tenure_num)

    df_out['tenure'] = tenure_num
    df_out['MonthlyCharges'] = monthly_num
    df_out['TotalCharges'] = total_num

    if 'Tenure_Group' not in df_out.columns:
        df_out['Tenure_Group'] = pd.cut(
            tenure_num,
            bins=[-1, 12, 24, 48, 100],
            labels=['0-1 yr', '1-2 yrs', '2-4 yrs', '4+ yrs']
        ).astype(str)

    if 'Charge_Ratio' not in df_out.columns:
        denom = monthly_num * np.maximum(tenure_num, 1.0)
        df_out['Charge_Ratio'] = np.where(monthly_num > 0, total_num / denom, 1.0)

    if 'avg_monthly_per_tenure' not in df_out.columns:
        df_out['avg_monthly_per_tenure'] = np.where(tenure_num > 0, monthly_num / tenure_num, monthly_num)

    return df_out


def build_customer_df(form_data):
    row = DEFAULT_FEATURES.copy()
    for k in row.keys():
        if k in form_data and form_data[k] != '':
            if k in ['SeniorCitizen', 'tenure']:
                row[k] = int(float(form_data[k]))
            elif k in ['MonthlyCharges', 'TotalCharges']:
                row[k] = float(form_data[k])
            else:
                row[k] = str(form_data[k])

    df_out = add_engineered_columns(pd.DataFrame([row]))
    df_out['SeniorCitizen'] = pd.to_numeric(df_out['SeniorCitizen'], errors='coerce').fillna(0).astype(int)

    if MODEL is not None and hasattr(MODEL, 'feature_names_in_'):
        for col in MODEL.feature_names_in_:
            if col not in df_out.columns:
                df_out[col] = 0.0
        df_out = df_out[list(MODEL.feature_names_in_)]
    return df_out, row


def get_top_feature_importances(model_obj, top_n=8):
    try:
        if model_obj is None or not hasattr(model_obj, 'named_steps'):
            return []
        prep = model_obj.named_steps.get('prep')
        clf = model_obj.named_steps.get('clf')
        if clf is None or not hasattr(clf, 'feature_importances_'):
            return []
        importances = clf.feature_importances_
        feat_names = list(prep.get_feature_names_out()) if prep is not None and hasattr(prep, 'get_feature_names_out') else []
        if not feat_names or len(feat_names) != len(importances):
            feat_names = [f'feature_{i}' for i in range(len(importances))]
        paired = sorted(zip(feat_names, importances), key=lambda x: x[1], reverse=True)[:top_n]
        return [{'feature': str(k).replace('num__', '').replace('cat__', ''), 'importance': round(float(v), 4)} for k, v in paired]
    except Exception:
        return []


def require_login():
    return 'user' in session


init_db()
MODEL = load_model()
METRICS = load_metrics()
SUMMARY = get_dataset_summary()


@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        u = request.form.get('username', '').strip()
        p = request.form.get('password', '').strip()
        if verify_user_credentials(u, p):
            session['user'] = u
            return redirect(url_for('home'))
        error = 'Invalid username or password.'
    return render_template('login.html', error=error)


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/')
@app.route('/home')
def home():
    if not require_login():
        return redirect(url_for('login'))
    return render_template('home.html', user=session['user'], summary=SUMMARY, metrics=METRICS)


@app.route('/dashboard')
@app.route('/analytics')
def analytics():
    if not require_login():
        return redirect(url_for('login'))
    charts_dir = os.path.join(WEB_DIR, 'static/charts')
    charts = sorted([f for f in os.listdir(charts_dir) if f.endswith('.png')]) if os.path.exists(charts_dir) else []
    return render_template(
        'analytics.html',
        top_features=get_top_feature_importances(MODEL),
        user=session['user'],
        summary=SUMMARY,
        metrics=METRICS,
        charts=charts,
    )


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    user_msg = None
    if request.method == 'POST' and request.form.get('action') == 'add_user':
        ok, msg = add_system_user(
            request.form.get('new_username', ''),
            request.form.get('new_password', 'user123'),
            request.form.get('new_role', 'analyst'),
        )
        user_msg = (ok, msg)
        if ok:
            session['predictor_user'] = request.form.get('new_username', '').strip()
    if request.method == 'POST' and request.form.get('predictor_user'):
        session['predictor_user'] = request.form.get('predictor_user').strip()
    active_predictor_user = session.get('predictor_user') or session.get('user', 'admin')
    all_users = get_all_users()

    if not require_login():
        return redirect(url_for('login'))

    single_result = None
    batch_preview = None
    batch_error = None
    form_values = DEFAULT_FEATURES.copy()

    if request.method == 'POST':
        action = request.form.get('action', 'single')

        if action == 'single':
            form_values.update(request.form.to_dict())
            df_in, row_dict = build_customer_df(request.form)
            if MODEL is not None:
                probs_arr = MODEL.predict_proba(df_in)
                prob = float(probs_arr[0][1]) if probs_arr.shape[1] > 1 else float(probs_arr[0][0])
                pred = int(prob >= 0.5)
            else:
                prob = 0.78 if row_dict['Contract'] == 'Month-to-month' else 0.22
                pred = int(prob >= 0.5)

            risk = 'High Risk' if prob >= 0.5 else ('Medium Risk' if prob >= 0.35 else 'Low Risk')
            log_prediction(session['user'], 'Single', row_dict, prob, pred)
            single_result = {
                'predicted_by': active_predictor_user,
                'prediction': 'Likely to Churn (1)' if pred == 1 else 'Likely to Stay (0)',
                'is_churn': pred == 1,
                'probability': round(prob * 100, 2),
                'risk': risk,
                'recommendation': (
                    'Offer contract upgrade (1-yr/2-yr discount), bundle TechSupport/OnlineSecurity, and review billing.'
                    if pred == 1 else
                    'Maintain service quality and offer loyalty rewards or value-add upgrades.'
                ),
            }

        elif action == 'batch':
            file = request.files.get('csv_file')
            if not file or file.filename == '':
                batch_error = 'Please upload a valid CSV file.'
            else:
                try:
                    df_batch = pd.read_csv(file)
                    work_df = df_batch.copy()
                    for col, default_val in DEFAULT_FEATURES.items():
                        if col not in work_df.columns:
                            work_df[col] = default_val
                    work_df = add_engineered_columns(work_df)
                    if MODEL is not None:
                        expected = list(getattr(MODEL, 'feature_names_in_', DEFAULT_FEATURES.keys()))
                        for col in expected:
                            if col not in work_df.columns:
                                work_df[col] = 0.0
                        probs = MODEL.predict_proba(work_df[expected])[:, 1]
                    else:
                        probs = np.where(work_df['Contract'] == 'Month-to-month', 0.75, 0.25)

                    preds = (probs >= 0.5).astype(int)
                    df_batch['Churn_Probability_%'] = np.round(probs * 100, 2)
                    df_batch['Predicted_Churn'] = np.where(preds == 1, 'Yes (1)', 'No (0)')
                    df_batch['Risk_Level'] = np.where(
                        probs >= 0.5, 'High Risk',
                        np.where(probs >= 0.35, 'Medium Risk', 'Low Risk')
                    )

                    for i in range(min(len(work_df), 50)):
                        log_prediction(session['user'], 'Batch CSV', work_df.iloc[i].to_dict(), float(probs[i]), int(preds[i]))

                    os.makedirs(OUTPUTS_DIR, exist_ok=True)
                    out_csv_path = os.path.join(OUTPUTS_DIR, 'batch_predictions_latest.csv')
                    df_batch.to_csv(out_csv_path, index=False)
                    batch_preview = {
                        'total_rows': len(df_batch),
                        'high_risk_count': int((probs >= 0.5).sum()),
                        'rows': df_batch.head(15).to_dict(orient='records'),
                        'columns': list(df_batch.columns),
                    }
                except Exception as e:
                    batch_error = f'Error processing CSV: {str(e)}'

    return render_template(
        'predictor.html',
        user=session['user'],
        all_users=all_users,
        active_predictor_user=active_predictor_user,
        user_msg=user_msg,
        form_values=form_values,
        single_result=single_result,
        batch_preview=batch_preview,
        batch_error=batch_error,
    )


@app.route('/download-batch')
def download_batch():
    if not require_login():
        return redirect(url_for('login'))
    path = os.path.join(OUTPUTS_DIR, 'batch_predictions_latest.csv')
    if os.path.exists(path):
        return send_file(path, as_attachment=True, download_name='churn_batch_predictions.csv')
    return redirect(url_for('predict'))


@app.route('/audit-log')
def audit_log():
    if not require_login():
        return redirect(url_for('login'))
    risk_filter = request.args.get('risk', 'ALL')
    with get_db_connection(dict_rows=True) as (_, cur):
        if risk_filter and risk_filter != 'ALL':
            cur.execute(
                _sql('SELECT * FROM prediction_logs WHERE risk_level = ? ORDER BY id DESC LIMIT 200'),
                (risk_filter,)
            )
        else:
            cur.execute('SELECT * FROM prediction_logs ORDER BY id DESC LIMIT 200')
        rows = cur.fetchall()
    return render_template('audit_log.html', user=session['user'], logs=[dict(r) for r in rows], risk_filter=risk_filter)


@app.route('/audit-log/export')
def export_audit_log():
    if not require_login():
        return redirect(url_for('login'))
    with get_db_connection() as (_, cur):
        try:
            cur.execute('SELECT * FROM prediction_logs ORDER BY id DESC')
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description] if cur.description else []
        except Exception:
            rows, cols = [], []
    buf = io.StringIO()
    writer = csv.writer(buf)
    if cols:
        writer.writerow(cols)
    writer.writerows(rows)
    return Response(
        buf.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=churn_audit_log.csv'},
    )


@app.errorhandler(404)
def handle_404(e):
    layout_path = os.path.join(WEB_DIR, 'templates', 'layout.html')
    if os.path.exists(layout_path):
        return render_template('layout.html'), 404
    return ('Page Not Found', 404)


@app.errorhandler(500)
def handle_500(e):
    return '<h3>Application Error</h3><p>An unexpected error occurred. Please check inputs or server logs.</p>', 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
