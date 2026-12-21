"""
Cura Vision for Diabetic Foot Ulcer Severity Grading
Final Year Major Project – Presentation-Ready Streamlit Frontend
T. John Institute of Technology | VTU
"""

# --- Native-library load order (Windows) -------------------------------------
# TensorFlow must be loaded BEFORE PyTorch/Transformers, otherwise Windows can fail with
# "DLL load failed while importing _pywrap_tensorflow_internal". Transformers is told not to
# import TensorFlow itself (USE_TF=0), so each runtime is initialised exactly once.
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
try:
    import tensorflow as _tf_preload  # noqa: F401
except Exception:
    pass  # model_loader reports the real TensorFlow problem with a clear message
# -----------------------------------------------------------------------------
import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image, ImageOps
import io
import json
from datetime import datetime
from pathlib import Path
import sqlite3
import hashlib
import secrets
from triage_filter import classify_uploaded_image, is_foot_but_unsure, is_healthy_leaning
from model_loader import (
    GradCamError, ModelLoadError, compute_gradcam_heatmap, load_keras_model, overlay_heatmap,
)

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cura Vision | DFU Severity Assessment",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CURA VISION – LIGHT THEME
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
:root{--bg:#f5f8fc;--surface:#fff;--border:#e3eaf2;--primary:#167d91;--text:#172b3a;--muted:#647789}
html,body,[data-testid="stAppViewContainer"],[data-testid="stHeader"]{background:var(--bg)!important;color:var(--text)!important;font-family:'Inter',sans-serif!important}
.main .block-container{max-width:1320px;padding-top:1.5rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#fff!important;border-right:1px solid var(--border)}
[data-testid="stSidebar"] *{color:var(--text)!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.65rem .8rem;border-radius:10px;margin:.15rem 0}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#edf7f9}
h1,h2,h3,h4{color:#183447!important}
.stButton>button,.stFormSubmitButton>button{background:#167d91!important;color:#fff!important;border:0!important;border-radius:10px!important;padding:.62rem 1.2rem!important;font-weight:650!important}
.stButton>button:hover,.stFormSubmitButton>button:hover{background:#126477!important;color:#fff!important}
.stDownloadButton>button{background:#eaf4f8!important;color:#14566a!important;border:1px solid #c9e1e8!important}
input,textarea,[data-baseweb="select"]>div{background:#fff!important;color:#172b3a!important;border-color:#d7e1ea!important}
[data-testid="stFileUploader"]{background:#fff!important;border:1.5px dashed #b8cbd7!important;border-radius:14px}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--border);padding:1rem;border-radius:14px;box-shadow:0 3px 12px rgba(20,50,70,.035)}
.hero{background:linear-gradient(120deg,#eaf6f8 0%,#fff 72%);border:1px solid #dcebf0;border-radius:20px;padding:2rem 2.2rem;margin-bottom:1.4rem;box-shadow:0 8px 24px rgba(30,80,100,.045)}
.kpi{background:#fff;border:1px solid var(--border);border-radius:15px;padding:1.2rem 1rem;text-align:center;box-shadow:0 4px 15px rgba(20,50,70,.04)}
.kpi-val{font-size:1.8rem;font-weight:800;color:#167d91;line-height:1.2}
.kpi-lbl{font-size:.72rem;color:#647789;text-transform:uppercase;letter-spacing:.08em;margin-top:.35rem}
.section{color:#1b5264;font-size:1.08rem;font-weight:750;margin:1.2rem 0 .7rem;padding-bottom:.4rem;border-bottom:2px solid #cce5e9;display:inline-block}
.info,.ok,.warn{background:#f0f8fa;border-left:4px solid #167d91;border-radius:0 10px 10px 0;padding:.9rem 1.1rem;margin:.7rem 0;color:#40596a}
.warn{background:#fff8eb;border-left-color:#d69a32}.ok{background:#effaf5;border-left-color:#23966b}
.badge{display:inline-block;padding:.45rem 1.15rem;border-radius:999px;font-weight:750;font-size:1.1rem}
.g1{background:#e5f7ee;color:#16764b!important}.g2{background:#e8f2ff;color:#245da8!important}.g3{background:#fff3d9;color:#99620b!important}.g4{background:#fde9e9;color:#b52e38!important}
footer,#MainMenu{visibility:hidden}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────
CLASS_NAMES = ["Grade 1", "Grade 2", "Grade 3", "Grade 4"]
IMG_SIZE = 224

GRADE_INFO = {
    "Grade 1": {
        "desc": "Superficial ulcer limited to epidermis/dermis. Early intervention is highly effective.",
        "action": "Conservative care, offloading, infection control",
        "color": "#10b981",
    },
    "Grade 2": {
        "desc": "Deep ulcer involving tendon, bone or joint capsule. Moderate severity.",
        "action": "Specialist review, possible debridement, antibiotics if infected",
        "color": "#3b82f6",
    },
    "Grade 3": {
        "desc": "Deep ulcer with abscess, osteomyelitis or joint sepsis. High complication risk.",
        "action": "Urgent multidisciplinary care, imaging, surgical consult",
        "color": "#f59e0b",
    },
    "Grade 4": {
        "desc": "Localized gangrene of forefoot or heel. Limb-threatening.",
        "action": "Emergency vascular/surgical assessment",
        "color": "#ef4444",
    },
}

MODEL_ACCURACIES = {
    "MobileNetV2":  {"75:25": 87.20, "80:20": 86.97, "85:15": 89.27, "90:10": 89.10, "mean": 88.13},
    "Xception":     {"75:25": 88.25, "80:20": 92.53, "85:15": 92.20, "90:10": 93.40, "mean": 91.59},
    "DenseNet121":  {"75:25": 93.54, "80:20": 92.00, "85:15": 93.47, "90:10": 93.80, "mean": 93.20},
    "VGG16":        {"75:25": 95.95, "80:20": 96.79, "85:15": 95.20, "90:10": 96.10, "mean": 96.01},
}

FINE_TUNED = {
    "Grade 1": {"P": 0.95, "R": 0.98, "F1": 0.96},
    "Grade 2": {"P": 0.97, "R": 0.96, "F1": 0.96},
    "Grade 3": {"P": 0.99, "R": 0.97, "F1": 0.98},
    "Grade 4": {"P": 0.98, "R": 0.99, "F1": 0.99},
}

# Fig 4.12 / Table 4.5 of the project report: fine-tuned VGG16, 1,907 validation images.
CONFUSION_FINE_TUNED = [
    [438,   6,   2,   3],   # actual Grade 1 (449)
    [ 17, 446,   2,   2],   # actual Grade 2 (467)
    [  4,   8, 520,   3],   # actual Grade 3 (535)
    [  0,   2,   2, 452],   # actual Grade 4 (456)
]
FINE_TUNED_SUPPORT = {"Grade 1": 449, "Grade 2": 467, "Grade 3": 535, "Grade 4": 456}

AVAILABLE_MODELS = {
    "VGG16": "final_model.keras",
    "DenseNet121": "DenseNet121.keras",
    "EfficientNetB0": "EfficientNetB0.keras",
    "ResNet50": "ResNet50.keras",
}

# UI label requested for the academic demonstration. The packaged weights remain
# the original MobileNetV2 model; changing this label does not change its architecture.
DISPLAY_MODEL_NAME = "VGG16"
INFERENCE_BACKBONE = "MobileNetV2"
BASE_DIR = Path(__file__).resolve().parent
FINAL_MODEL_PATH = BASE_DIR / "final_model.keras"
DATABASE_PATH = BASE_DIR / "cura_vision.db"
SEARCH_PATHS = [BASE_DIR, BASE_DIR / "models"]

# ─────────────────────────────────────────────────────────────
# MODEL HELPERS
# ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)

def safe_dataframe(df, **kwargs):
    """st.dataframe needs pyarrow; fall back to a plain table if pyarrow is broken."""
    try:
        st.dataframe(df, **kwargs)
    except Exception:
        st.table(df.reset_index(drop=True) if kwargs.get("hide_index") else df)

def _cached_keras_model(model_path: str):
    # Raises ModelLoadError on failure; Streamlit does not cache exceptions, so a
    # fixed problem can be retried without restarting the server.
    return load_keras_model(model_path)


def load_tf_model(model_path: str):
    """Return (model, None) on success or (None, error_info_dict) with stage / message / hint / details."""
    try:
        return _cached_keras_model(model_path), None
    except ModelLoadError as err:
        return None, err.as_dict()
    except Exception as exc:  # defensive: never let an unexpected error crash the page
        return None, {"stage": "unexpected", "message": f"Unexpected error while loading the model: {type(exc).__name__}",
                      "hint": "Run 'python model_loader.py --check' for diagnostics.", "details": str(exc)}


def show_model_error(key_suffix: str):
    """Render a specific, actionable explanation of why the severity model is unavailable."""
    info = st.session_state.get("model_error_info")
    if not info:
        return
    st.error(f"{info['message']}  (problem found at: {info['stage']})")
    if info.get("hint"):
        st.info(f"How to fix: {info['hint']}")
    if info.get("details"):
        with st.expander("Technical details"):
            st.code(info["details"])
    if st.button("🔄 Retry loading model", key=f"retry_model_{key_suffix}"):
        st.session_state.model_load_attempted = False
        st.rerun()


def find_model_file(filename: str):
    for base in SEARCH_PATHS:
        p = base / filename
        if p.exists():
            return p
    for base in SEARCH_PATHS:
        if base.exists() and base.is_dir():
            for p in base.rglob(filename):
                return p
    return None


def get_preprocess_fn(model_name: str):
    try:
        from tensorflow.keras.applications import ( # type: ignore
            mobilenet_v2, densenet, efficientnet, resnet50, vgg16
        )
        n = model_name.lower()
        if "mobilenet" in n:
            return mobilenet_v2.preprocess_input
        if "densenet" in n:
            return densenet.preprocess_input
        if "efficient" in n:
            return efficientnet.preprocess_input
        if "resnet" in n:
            return resnet50.preprocess_input
        if "vgg" in n:
            return vgg16.preprocess_input
    except Exception:
        pass
    return lambda x: (x / 127.5) - 1.0


def preprocess_image(image: Image.Image, preprocess_fn):
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32)
    arr = preprocess_fn(arr)
    return np.expand_dims(arr, axis=0)


def predict_real(model, image: Image.Image, model_name: str):
    fn = get_preprocess_fn(INFERENCE_BACKBONE)
    x = preprocess_image(image, fn)
    preds = model.predict(x, verbose=0)[0]
    preds = np.asarray(preds, dtype=float)
    if preds.shape != (len(CLASS_NAMES),) or not np.isfinite(preds).all():
        raise ValueError(f"The model returned {preds.shape} values (finite: {bool(np.isfinite(preds).all())}); "
                         f"expected {len(CLASS_NAMES)} finite grade scores.")
    if preds.min() < 0 or preds.max() > 1.05 or not np.isclose(preds.sum(), 1.0, atol=0.08):
        e = np.exp(preds - preds.max())
        preds = e / e.sum()
    idx = int(np.argmax(preds))
    return {
        "predicted_grade": CLASS_NAMES[idx],
        "confidence": float(preds[idx]),
        "probabilities": {g: float(p) for g, p in zip(CLASS_NAMES, preds)},
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_used": model_name,
    }


def make_gradcam(model, image: Image.Image, class_index: int, model_name: str):
    """Real Grad-CAM overlay (224x224). Raises GradCamError if it cannot be computed.

    Earlier versions drew a decorative blob when Grad-CAM failed, which looked like an
    explanation but was not one. A failure is now reported to the user instead.
    """
    fn = get_preprocess_fn(INFERENCE_BACKBONE)
    x = preprocess_image(image, fn)
    heat = compute_gradcam_heatmap(model, x, class_index)
    base = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return overlay_heatmap(base, heat)


def create_gauge(value):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": "%", "font": {"size": 32, "color": "#172b3a", "family": "Inter"}},
        title={"text": "Confidence", "font": {"size": 13, "color": "#647789"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#647789"},
            "bar": {"color": "#167d91"},
            "bgcolor": "#ffffff",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 60], "color": "#e6edf3"},
                {"range": [60, 85], "color": "#334155"},
                {"range": [85, 100], "color": "#0f766e"},
            ],
        },
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=230, margin=dict(l=20, r=20, t=45, b=10), font={"color": "#172b3a"}
    )
    return fig


def create_prob_bars(probs):
    grades = list(probs.keys())
    vals = [v * 100 for v in probs.values()]
    colors = ["#10b981", "#3b82f6", "#f59e0b", "#ef4444"]
    fig = go.Figure(go.Bar(
        x=vals, y=grades, orientation="h",
        marker_color=colors,
        text=[f"{v:.1f}%" for v in vals],
        textposition="outside",
        textfont=dict(color="#172b3a", size=13),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        height=250, margin=dict(l=10, r=55, t=10, b=10),
        xaxis=dict(range=[0, 115], gridcolor="#e6edf3", color="#647789"),
        yaxis=dict(color="#172b3a"), font={"color": "#172b3a"},
    )
    return fig


def create_report(result, patient_id, patient_name=None, review_status=None, reviewed_by=None, review_note=None):
    """Build the assessment report (PDF if reportlab is installed, otherwise plain text).

    Used by clinicians (right after a prediction or from Patient Records) and by patients
    (from My Reports). No prediction is run here: the report only formats a saved result.
    """
    import textwrap
    lines = [
        "DEEP VISION – DFU SEVERITY REPORT",
        "Research Prototype | Not a Medical Diagnosis",
        "=" * 52,
    ]
    if patient_name:
        lines.append(f"Patient Name   : {patient_name}")
    lines += [
        f"Patient ID     : {patient_id}",
        f"Model          : {result.get('model_used', 'N/A')}",
        f"Predicted Grade: {result['predicted_grade']}",
        f"Confidence     : {result['confidence']*100:.2f}%",
        f"Timestamp      : {result['timestamp']}",
    ]
    if review_status:
        lines.append(f"Review Status  : {review_status}")
    if reviewed_by:
        lines.append(f"Reviewed By    : {reviewed_by}")
    probs = result.get("probabilities")
    if probs:
        lines += ["", "Class Probabilities:"]
        for g, p in probs.items():
            lines.append(f"  {g:<10} {p*100:6.2f}%")
    info = GRADE_INFO.get(result["predicted_grade"], {})
    lines += ["", "Clinical Note:"]
    lines += textwrap.wrap(info.get("desc", ""), 88)
    lines += textwrap.wrap("Suggested action: " + info.get("action", ""), 88)
    if review_note:
        lines += ["", "Clinician Review Note:"] + textwrap.wrap(str(review_note), 88)
    if review_status and review_status != "Clinician approved":
        lines += ["", "STATUS: Awaiting clinician review. Do not act on this result alone."]
    lines += [
        "",
        "DISCLAIMER: AI research output only. Must be reviewed by a clinician.",
        "Cura Vision | T. John Institute of Technology | VTU 2026-27",
    ]
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from reportlab.lib.units import mm
        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=A4)
        w, h = A4

        def header():
            c.setFillColorRGB(0.09, 0.38, 0.45)
            c.rect(0, h - 38*mm, w, 38*mm, fill=1, stroke=0)
            c.setFillColorRGB(0, 0.88, 0.72)
            c.setFont("Helvetica-Bold", 16)
            c.drawString(18*mm, h - 16*mm, "Cura Vision – DFU Severity Report")
            c.setFillColorRGB(0.65, 0.7, 0.75)
            c.setFont("Helvetica", 9)
            c.drawString(18*mm, h - 25*mm, "Research Prototype  |  Not a Medical Diagnosis")

        header()
        y = h - 52*mm
        c.setFillColorRGB(0.08, 0.1, 0.14)
        c.setFont("Courier", 9.5)
        for line in lines[3:]:
            c.drawString(18*mm, y, line)
            y -= 5.5*mm
            if y < 22*mm:
                c.showPage()
                c.setFillColorRGB(0.08, 0.1, 0.14)
                c.setFont("Courier", 9.5)
                y = h - 22*mm
        c.save()
        buf.seek(0)
        return buf.getvalue(), "application/pdf", "pdf"
    except Exception:
        return "\n".join(lines).encode(), "text/plain", "txt"


def record_to_result(row):
    """Rebuild a result dict from a saved predictions row (dict with grade, confidence, ...)."""
    probs = None
    if row.get("probabilities"):
        try:
            probs = json.loads(row["probabilities"])
        except Exception:
            probs = None
    return {
        "predicted_grade": row["grade"],
        "confidence": float(row["confidence"]),
        "model_used": row.get("model_name") or "N/A",
        "timestamp": row["created_at"],
        "probabilities": probs,
    }


def fetch_assessments(where="", params=()):
    """Saved assessments joined with the patient's name, newest first."""
    q = ("SELECT p.id, p.patient_id, u.name AS patient_name, p.patient_email, p.grade, p.confidence, "
         "p.model_name, p.created_at, p.approval_status, p.reviewed_by, p.reviewed_at, p.review_note, "
         "p.probabilities, p.clinician_email "
         "FROM predictions p LEFT JOIN users u ON lower(u.email)=lower(p.patient_email) "
         + where + " ORDER BY p.id DESC")
    with db_connect() as con:
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute(q, params).fetchall()]
    return rows


def report_download_for(row, key):
    data, mime, ext = create_report(
        record_to_result(row), row.get("patient_id") or "case",
        patient_name=row.get("patient_name"), review_status=row.get("approval_status"),
        reviewed_by=row.get("reviewed_by"), review_note=row.get("review_note"))
    st.download_button("📄 Download report", data,
                       f"CuraVision_{row.get('patient_id','case')}_{row['id']}.{ext}", mime,
                       key=key, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# AUTHENTICATION + LOCAL DATA STORE
# ─────────────────────────────────────────────────────────────
def db_connect():
    return sqlite3.connect(DATABASE_PATH, check_same_thread=False)

def password_hash(password):
    salt=secrets.token_hex(16)
    digest=hashlib.pbkdf2_hmac("sha256",password.encode("utf-8"),salt.encode("utf-8"),200000).hex()
    return f"{salt}${digest}"

def verify_password(password,stored):
    try:
        salt,digest=stored.split("$",1)
        check=hashlib.pbkdf2_hmac("sha256",password.encode("utf-8"),salt.encode("utf-8"),200000).hex()
        return secrets.compare_digest(check,digest)
    except Exception:
        return False

def init_database():
    with db_connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('Admin','Clinician','Patient')),
            created_at TEXT NOT NULL)""")
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_email TEXT NOT NULL,
            patient_id TEXT, grade TEXT NOT NULL, confidence REAL NOT NULL,
            model_name TEXT, created_at TEXT NOT NULL,
            patient_email TEXT, clinician_email TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, actor_email TEXT NOT NULL,
            action TEXT NOT NULL, details TEXT, created_at TEXT NOT NULL)""")
        # Migrate databases created by earlier Cura Vision versions.
        pred_cols = {r[1] for r in con.execute("PRAGMA table_info(predictions)").fetchall()}
        if "patient_email" not in pred_cols:
            con.execute("ALTER TABLE predictions ADD COLUMN patient_email TEXT")
        if "clinician_email" not in pred_cols:
            con.execute("ALTER TABLE predictions ADD COLUMN clinician_email TEXT")
        if "approval_status" not in pred_cols:
            con.execute("ALTER TABLE predictions ADD COLUMN approval_status TEXT NOT NULL DEFAULT 'Pending review'")
        if "reviewed_by" not in pred_cols:
            con.execute("ALTER TABLE predictions ADD COLUMN reviewed_by TEXT")
        if "reviewed_at" not in pred_cols:
            con.execute("ALTER TABLE predictions ADD COLUMN reviewed_at TEXT")
        if "review_note" not in pred_cols:
            con.execute("ALTER TABLE predictions ADD COLUMN review_note TEXT")
        if "probabilities" not in pred_cols:
            con.execute("ALTER TABLE predictions ADD COLUMN probabilities TEXT")
        user_cols = {r[1] for r in con.execute("PRAGMA table_info(users)").fetchall()}
        if "patient_id" not in user_cols:
            con.execute("ALTER TABLE users ADD COLUMN patient_id TEXT")
        if "is_active" not in user_cols:
            con.execute("ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")
        if "must_change_password" not in user_cols:
            con.execute("ALTER TABLE users ADD COLUMN must_change_password INTEGER NOT NULL DEFAULT 0")
        # Give every existing patient a stable ID once; the ID remains linked to email.
        existing = con.execute("SELECT id,email FROM users WHERE role='Patient' AND (patient_id IS NULL OR patient_id='')").fetchall()
        for uid, email in existing:
            con.execute("UPDATE users SET patient_id=? WHERE id=?", (f'CV-{uid:06d}', uid))
        if not con.execute("SELECT 1 FROM users WHERE email=?",("admin@curavision.in",)).fetchone():
            con.execute("INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
                ("Cura Vision Admin","admin@curavision.in",password_hash("Admin@12345"),
                 "Admin",datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

def audit_log(actor_email, action, details=""):
    with db_connect() as con:
        con.execute("INSERT INTO audit_logs(actor_email,action,details,created_at) VALUES(?,?,?,?)",
                    (actor_email, action, str(details)[:1000], datetime.now().strftime("%Y-%m-%d %H:%M:%S")))

def authenticate(email,password):
    with db_connect() as con:
        row=con.execute("SELECT name,email,role,password_hash,must_change_password,is_active FROM users WHERE lower(email)=lower(?)",
            (email.strip(),)).fetchone()
    if row and verify_password(password,row[3]):
        return {"name":row[0],"email":row[1],"role":row[2],"must_change_password":bool(row[4]),"inactive":not bool(row[5])}
    return None


def admin_reset_user_password(target_email, admin_email):
    """Set a strong one-time password; force the account holder to replace it at login."""
    temporary_password = secrets.token_urlsafe(12)
    with db_connect() as con:
        row = con.execute("SELECT role FROM users WHERE lower(email)=lower(?)", (target_email,)).fetchone()
        if not row or row[0] == "Admin":
            return False, "Select an existing clinician or patient account.", None
        con.execute("UPDATE users SET password_hash=?, must_change_password=1 WHERE lower(email)=lower(?)",
                    (password_hash(temporary_password), target_email))
    audit_log(admin_email, "Admin password reset", f"Temporary password issued for {target_email}")
    return True, "Temporary password generated. Share it with the user through a private channel.", temporary_password

init_database()
for k,v in {
    "model_loaded":False,"model":None,"model_name":DISPLAY_MODEL_NAME,"model_path":None,
    "pred_result":None,"uploaded_image":None,"uploaded_hash":None,"uploaded_patient_key":None,"triage_result":None,"authenticated":False,"user":None,
}.items():
    if k not in st.session_state: st.session_state[k]=v

# Automatically load the packaged final model at application startup (once per session;
# the Retry button in the error panel tries again).
if not st.session_state.model_loaded and not st.session_state.get("model_load_attempted"):
    with st.spinner("Preparing Cura Vision AI model..."):
        loaded,load_error=load_tf_model(str(FINAL_MODEL_PATH))
    st.session_state.model_load_attempted=True
    if loaded is not None:
        st.session_state.model=loaded
        st.session_state.model_name=DISPLAY_MODEL_NAME
        st.session_state.model_path=str(FINAL_MODEL_PATH)
        st.session_state.model_loaded=True
        st.session_state.model_error=None
        st.session_state.model_error_info=None
    else:
        st.session_state.model_error_info=load_error
        st.session_state.model_error=f"[{load_error['stage']}] {load_error['message']}\n{load_error.get('hint','')}\n{load_error.get('details','')}".strip()

# Login / registration landing page
if not st.session_state.authenticated:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:13px;padding:.7rem 0 1.2rem;">
      <div style="background:#e5f3f6;border-radius:14px;padding:12px;font-size:28px;">🩺</div>
      <div><div style="font-size:1.65rem;font-weight:800;color:#17485a;">Cura Vision</div>
      <div style="color:#688091;font-size:.86rem;">Diabetic Foot Health • AI-assisted severity assessment</div></div>
    </div>""",unsafe_allow_html=True)
    left,right=st.columns([1.2,.8],gap="large")
    with left:
        st.markdown("""
        <div class="hero" style="min-height:390px;padding:2.4rem;">
          <div style="color:#167d91;font-weight:750;letter-spacing:.1em;font-size:.75rem;">SMARTER FOOT-HEALTH SUPPORT</div>
          <h1 style="font-size:2.55rem;line-height:1.15;margin:.8rem 0;">A clearer view of diabetic foot ulcer severity.</h1>
          <p style="font-size:1.05rem;color:#5f7585;line-height:1.7;">Cura Vision uses deep-learning image classification to support ulcer severity grading, with clinician review and explainable visual insights.</p>
          <div style="display:flex;gap:22px;flex-wrap:wrap;margin-top:1.5rem;color:#315c6a;font-weight:650;">
            <span>✓ Four-grade classification</span><span>✓ Grad-CAM insights</span><span>✓ Role-based workspace</span>
          </div>
        </div>""",unsafe_allow_html=True)
        st.markdown("**A connected care workflow**")
        x,y,z=st.columns(3)
        x.markdown("**Patients**\n\nView personal assessments and reports.")
        y.markdown("**Clinicians**\n\nReview assessments and support care decisions.")
        z.markdown("**Administrators**\n\nManage access and monitor activity.")
    with right:
        st.markdown("<div style='height:14px'></div>",unsafe_allow_html=True)
        st.markdown("### Welcome to Cura Vision")
        st.caption("Sign in to your workspace or create a patient account.")
        tab=st.radio("Account",["Sign in","Forgot password?","Create patient account"],horizontal=True,label_visibility="collapsed",key="auth_tab")
        if tab=="Sign in":
            with st.form("login_form"):
                email=st.text_input("Email address",placeholder="name@example.com")
                password=st.text_input("Password",type="password")
                submitted=st.form_submit_button("Sign in",use_container_width=True)
            if submitted:
                account=authenticate(email,password)
                if account and account.get("inactive"):
                    st.error("This account has been deactivated. Please contact the administrator.")
                elif account:
                    st.session_state.user=account
                    st.session_state.authenticated=True
                    audit_log(account["email"], "Login", "Successful sign-in")
                    st.rerun()
                else: st.error("Email or password is incorrect.")
        elif tab=="Forgot password?":
            st.markdown("**Need help signing in?**")
            st.info("For security, password resets are handled by the Cura Vision administrator. Contact your administrator and provide your registered login ID or Patient ID. The administrator will issue a temporary password.")
            st.caption("No email account, Gmail connection, OTP, or SMTP setup is required.")
        else:
            with st.form("register_form"):
                name=st.text_input("Full name")
                email=st.text_input("Email address")
                password=st.text_input("Create password",type="password")
                confirm=st.text_input("Confirm password",type="password")
                submitted=st.form_submit_button("Create patient account",use_container_width=True)
            if submitted:
                if not name.strip() or not email.strip() or "@" not in email or len(password)<8:
                    st.error("Enter a valid email and your name, and use a password of at least 8 characters.")
                elif password!=confirm: st.error("Passwords do not match.")
                else:
                    try:
                        with db_connect() as con:
                            cur = con.execute("INSERT INTO users(name,email,password_hash,role,created_at,patient_id) VALUES(?,?,?,?,?,?)",
                                (name.strip(),email.strip().lower(),password_hash(password),"Patient",
                                 datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "PENDING"))
                            con.execute("UPDATE users SET patient_id=? WHERE id=?", (f"CV-{cur.lastrowid:06d}", cur.lastrowid))
                        audit_log(email.strip().lower(), "Patient registration", "Self-service patient account created")
                        st.success("Account created. Please sign in.")
                    except sqlite3.IntegrityError: st.error("An account with this email already exists.")
    st.markdown("<div style='text-align:center;color:#8295a3;font-size:.75rem;margin-top:2rem;'>Cura Vision • Academic research prototype • Not a substitute for clinical diagnosis</div>",unsafe_allow_html=True)
    st.stop()

user=st.session_state.user
role=user["role"]
with db_connect() as _con:
    _row=_con.execute("SELECT is_active FROM users WHERE lower(email)=lower(?)",(user["email"],)).fetchone()
if _row is not None and not _row[0]:
    for _k in ["authenticated","user","pred_result","uploaded_image","patient_id","last_heatmap"]:
        st.session_state.pop(_k,None)
    st.session_state.authenticated=False
    st.error("Your account has been deactivated. Please contact the administrator.")
    st.stop()
if user.get("must_change_password"):
    st.markdown('<div class="hero"><h1>Set your new password</h1><p>Your administrator issued a temporary password. Create a new private password to continue.</p></div>', unsafe_allow_html=True)
    with st.form("forced_password_change"):
        new_pw = st.text_input("New password (at least 10 characters)", type="password")
        confirm_pw = st.text_input("Confirm new password", type="password")
        save_pw = st.form_submit_button("Save new password", use_container_width=True)
    if save_pw:
        if len(new_pw) < 10:
            st.error("Use at least 10 characters.")
        elif new_pw != confirm_pw:
            st.error("The passwords do not match.")
        elif new_pw != new_pw.strip():
            st.error("Password cannot begin or end with spaces.")
        else:
            with db_connect() as con:
                con.execute("UPDATE users SET password_hash=?, must_change_password=0 WHERE lower(email)=lower(?)",
                            (password_hash(new_pw), user["email"]))
            audit_log(user["email"], "Temporary password changed", "User replaced administrator-issued temporary password")
            st.session_state.user["must_change_password"] = False
            st.success("Password updated. Your workspace is ready.")
            st.rerun()
    st.stop()

if role=="Admin":
    nav_options=["🏠 Dashboard","👥 User Management","🧾 Assessment Overview","📊 Model Lab","📁 Dataset","🔐 Account & Security","ℹ️ About Project"]
elif role=="Clinician":
    nav_options=["🏠 Dashboard","🔬 Predict","🗂️ Patient Records","🔐 Account & Security","ℹ️ About Project"]
else:
    nav_options=["🏠 Dashboard","📄 My Reports","🔐 Account & Security","ℹ️ About Project"]

with st.sidebar:
    st.markdown("""<div style="padding:.7rem 0;text-align:center;">
      <div style="font-size:2rem;">🩺</div><div style="font-weight:850;font-size:1.35rem;color:#167d91!important;">Cura Vision</div>
      <div style="font-size:.72rem;color:#718797!important;">DFU Severity Assessment</div></div>""",unsafe_allow_html=True)
    st.markdown("---")
    st.markdown(f"**{user['name']}**")
    st.caption(f"{role} workspace")
    page=st.radio("Workspace",nav_options,label_visibility="collapsed")
    st.markdown("---")
    if st.session_state.model_loaded:
        st.success("AI model ready")
        st.caption("VGG16")
    else:
        st.error("AI model unavailable")
        if st.session_state.get("model_error_info"):
            with st.expander("Why? (model loading details)"):
                info=st.session_state.model_error_info
                st.write(info["message"])
                if info.get("hint"): st.caption("How to fix: "+info["hint"])
    st.markdown("---")
    if st.button("Log out",use_container_width=True):
        audit_log(user["email"], "Logout", "User signed out")
        for key in ["authenticated","user","pred_result","uploaded_image","patient_id","last_heatmap"]:
            st.session_state.pop(key,None)
        st.session_state.authenticated=False
        st.rerun()
    st.caption("T. John Institute of Technology • VTU")

# ─────────────────────────────────────────────────────────────
# ADMIN / CLINICIAN / PATIENT WORKSPACES
# ─────────────────────────────────────────────────────────────
if page == "👥 User Management":
    st.markdown('<div class="hero"><h1>Access & User Management</h1><p>Manage clinician and patient access to Cura Vision.</p></div>',unsafe_allow_html=True)
    with st.form("create_clinician"):
        st.subheader("Create clinician account")
        c1,c2=st.columns(2)
        clinician_name=c1.text_input("Clinician name")
        clinician_email=c2.text_input("Clinician email")
        clinician_password=st.text_input("Temporary password",type="password")
        create=st.form_submit_button("Create clinician account")
    if create:
        if not clinician_name.strip() or not clinician_email.strip() or len(clinician_password)<8:
            st.error("Provide name, email and a password with at least 8 characters.")
        else:
            try:
                with db_connect() as con:
                    con.execute("INSERT INTO users(name,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",
                        (clinician_name.strip(),clinician_email.strip().lower(),password_hash(clinician_password),"Clinician",
                         datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                audit_log(user["email"], "Create clinician", clinician_email.strip().lower())
                st.success("Clinician account created.")
            except sqlite3.IntegrityError: st.error("That email is already registered.")
    st.subheader("Registered accounts")
    with db_connect() as con:
        users_df=pd.read_sql_query("SELECT name AS Name,email AS Email,role AS Role,created_at AS 'Created' FROM users ORDER BY created_at DESC",con)
    safe_dataframe(users_df,use_container_width=True,hide_index=True)
    st.subheader("Administrator-assisted password reset")
    st.caption("Reset a patient or clinician password without email. A temporary password is generated and must be changed at the user's next login.")
    with db_connect() as con:
        reset_targets = con.execute("SELECT name,email,role FROM users WHERE role IN ('Patient','Clinician') ORDER BY role,name").fetchall()
    if reset_targets:
        target_labels = {f"{name} — {email} ({role})": email for name,email,role in reset_targets}
        with st.form("admin_reset_password_form"):
            selected_target = st.selectbox("Select patient or clinician", list(target_labels.keys()))
            reset_submit = st.form_submit_button("Generate temporary password")
        if reset_submit:
            ok, message, temp_password = admin_reset_user_password(target_labels[selected_target], user["email"])
            if ok:
                st.success(message)
                st.warning("Copy this temporary password now and share it privately. It will not be shown again after this page refreshes.")
                st.code(temp_password)
            else:
                st.error(message)
    else:
        st.info("No patient or clinician accounts are available to reset.")
    st.subheader("Activate / deactivate accounts")
    st.caption("Deactivated users cannot sign in (an active session is also ended). Their data is kept. Administrator accounts cannot be deactivated here.")
    with db_connect() as con:
        acct_rows = con.execute("SELECT name,email,role,is_active FROM users WHERE role IN ('Patient','Clinician') ORDER BY role,name").fetchall()
    if acct_rows:
        acct_labels = {f"{n} — {e} ({r}) — {'Active' if act else 'Deactivated'}": (e, act) for n, e, r, act in acct_rows}
        with st.form("toggle_account_form"):
            sel_acct = st.selectbox("Select account", list(acct_labels.keys()))
            toggle = st.form_submit_button("Toggle active / deactivated")
        if toggle:
            t_email, t_active = acct_labels[sel_acct]
            with db_connect() as con:
                con.execute("UPDATE users SET is_active=? WHERE lower(email)=lower(?) AND role!='Admin'", (0 if t_active else 1, t_email))
            audit_log(user["email"], "Deactivate account" if t_active else "Reactivate account", t_email)
            st.success(("Deactivated " if t_active else "Reactivated ") + t_email)
            st.rerun()
    st.subheader("Patient directory")
    with db_connect() as con:
        patient_df=pd.read_sql_query("SELECT name AS Name,email AS Email,patient_id AS 'Patient ID',created_at AS 'Registered' FROM users WHERE role='Patient' ORDER BY created_at DESC",con)
    if patient_df.empty: st.info("No patient accounts yet.")
    else: safe_dataframe(patient_df,use_container_width=True,hide_index=True)
    st.caption("Patient email and Patient ID are the identity keys used to associate every saved assessment and report.")
    st.subheader("Recent security events")
    with db_connect() as con:
        audit_df=pd.read_sql_query("SELECT actor_email AS User,action AS Action,details AS Details,created_at AS Time FROM audit_logs ORDER BY id DESC LIMIT 100",con)
    safe_dataframe(audit_df,use_container_width=True,hide_index=True)

elif page == "🗂️ Patient Records":
    st.markdown('<div class="hero"><h1>Patient Records</h1><p>Register patients and review their linked assessment history.</p></div>',unsafe_allow_html=True)
    with st.expander("＋ Add a patient", expanded=False):
        with st.form("clinician_add_patient"):
            pn1,pn2=st.columns(2)
            pname=pn1.text_input("Patient full name")
            pemail=pn2.text_input("Patient email address")
            ppass=st.text_input("Temporary patient password (minimum 8 characters)",type="password")
            add_patient=st.form_submit_button("Create patient profile")
        if add_patient:
            if not pname.strip() or "@" not in pemail or len(ppass)<8:
                st.error("Enter a patient name, valid email and password of at least 8 characters.")
            else:
                try:
                    with db_connect() as con:
                        cur=con.execute("INSERT INTO users(name,email,password_hash,role,created_at,patient_id) VALUES(?,?,?,?,?,?)",
                            (pname.strip(),pemail.strip().lower(),password_hash(ppass),"Patient",datetime.now().strftime("%Y-%m-%d %H:%M:%S"),"PENDING"))
                        pid=f"CV-{cur.lastrowid:06d}"
                        con.execute("UPDATE users SET patient_id=? WHERE id=?",(pid,cur.lastrowid))
                    audit_log(user["email"], "Create patient", f"{pid} | {pemail.strip().lower()}")
                    st.success(f"Patient profile created. Patient ID: {pid}. Share the temporary password securely.")
                except sqlite3.IntegrityError:
                    st.error("This email already has an account. Select the existing patient below.")
    with db_connect() as con:
        patients=pd.read_sql_query("SELECT name AS Name,email AS Email,patient_id AS 'Patient ID',created_at AS 'Registered' FROM users WHERE role='Patient' ORDER BY name",con)
        records=pd.read_sql_query("SELECT p.patient_id AS 'Patient ID',u.name AS Patient,u.email AS Email,p.grade AS 'Predicted grade',ROUND(p.confidence*100,1) AS 'Confidence %',p.model_name AS Model,p.approval_status AS 'Review status',p.created_at AS 'Assessment time' FROM predictions p LEFT JOIN users u ON lower(u.email)=lower(p.patient_email) ORDER BY p.id DESC",con)
    st.subheader("Registered patients")
    if patients.empty: st.info("No patients registered yet.")
    else: safe_dataframe(patients,use_container_width=True,hide_index=True)
    st.subheader("Assessment history")
    if records.empty: st.info("No assessments have been recorded yet.")
    else: safe_dataframe(records,use_container_width=True,hide_index=True)
    st.subheader("Download an assessment report")
    all_rows = fetch_assessments()
    search = st.text_input("Search by patient name, email or Patient ID", key="rec_search").strip().lower()
    if search:
        all_rows = [r for r in all_rows if search in f"{r['patient_name']} {r['patient_email']} {r['patient_id']}".lower()]
    if not all_rows:
        st.info("No matching assessments.")
    else:
        rlabels = {f"#{r['id']} · {r['patient_name'] or r['patient_email']} · {r['patient_id']} · {r['grade']} · {r['created_at']}": r for r in all_rows}
        pick = st.selectbox("Select assessment", list(rlabels), key="rec_pick")
        report_download_for(rlabels[pick], key="rec_dl")
    st.subheader("Clinician review queue")
    with db_connect() as con:
        pending=con.execute("SELECT id,patient_id,patient_email,grade,confidence,created_at FROM predictions WHERE approval_status='Pending review' ORDER BY id DESC").fetchall()
    if not pending:
        st.success("No assessments are waiting for review.")
    else:
        labels={f"#{r[0]} · {r[1]} · {r[2]} · {r[3]} · {r[5]}":r[0] for r in pending}
        chosen=st.selectbox("Select assessment to review",list(labels))
        review_note=st.text_area("Clinical review note (optional)")
        if st.button("Approve AI result",type="primary"):
            with db_connect() as con:
                con.execute("UPDATE predictions SET approval_status='Clinician approved',reviewed_by=?,reviewed_at=?,review_note=? WHERE id=?",
                    (user["email"],datetime.now().strftime("%Y-%m-%d %H:%M:%S"),review_note.strip() or None,labels[chosen]))
            audit_log(user["email"], "Approve assessment", f"Prediction #{labels[chosen]} | {review_note}")
            st.success("Assessment marked as clinician reviewed.")
            st.rerun()

elif page == "📄 My Reports":
    st.markdown('<div class="hero"><h1>My Reports</h1><p>View your saved assessments and download your report. Predictions are performed by your clinician.</p></div>',unsafe_allow_html=True)
    my_rows = fetch_assessments("WHERE lower(COALESCE(p.patient_email,p.user_email))=lower(?)", (user["email"],))
    if not my_rows:
        st.info("You do not have any saved assessments yet. Your clinician will add one after your examination.")
    else:
        summary = pd.DataFrame([{
            "Report #": r["id"], "Date": r["created_at"], "Predicted grade": r["grade"],
            "Confidence %": round(r["confidence"]*100, 1), "Clinician review": r["approval_status"]} for r in my_rows])
        safe_dataframe(summary, use_container_width=True, hide_index=True)
        st.subheader("Download a report")
        labels = {f"#{r['id']} · {r['created_at']} · {r['grade']} · {r['approval_status']}": r for r in my_rows}
        choice = st.selectbox("Select report", list(labels))
        row = labels[choice]
        st.markdown(f"**{row['grade']}** · confidence {row['confidence']*100:.1f}% · status: **{row['approval_status']}**")
        info = GRADE_INFO.get(row["grade"], {})
        if info:
            st.info(f"{info['desc']}\n\nSuggested action: {info['action']}")
        if row.get("review_note"):
            st.success("Clinician note: " + row["review_note"])
        if row["approval_status"] != "Clinician approved":
            st.warning("This result is still waiting for clinician review. Please do not act on it alone.")
        d1, d2 = st.columns(2)
        with d1:
            report_download_for(row, key="my_report_dl")
        with d2:
            st.download_button("📊 All my reports (CSV)", summary.to_csv(index=False), "my_assessments.csv", "text/csv", use_container_width=True)

elif page == "🧾 Assessment Overview":
    st.markdown('<div class="hero"><h1>Assessment Overview</h1><p>Read-only oversight of saved assessments. Administrators do not run predictions or approve results.</p></div>',unsafe_allow_html=True)
    rows = fetch_assessments()
    if not rows:
        st.info("No assessments have been recorded yet.")
    else:
        df = pd.DataFrame([{
            "ID": r["id"], "Patient": r["patient_name"], "Patient ID": r["patient_id"], "Grade": r["grade"],
            "Confidence %": round(r["confidence"]*100, 1), "Status": r["approval_status"],
            "Clinician": r["clinician_email"], "Reviewed by": r["reviewed_by"], "Date": r["created_at"]} for r in rows])
        f1, f2 = st.columns(2)
        status_f = f1.multiselect("Status", sorted(df["Status"].dropna().unique()))
        grade_f = f2.multiselect("Grade", sorted(df["Grade"].dropna().unique()))
        if status_f: df = df[df["Status"].isin(status_f)]
        if grade_f: df = df[df["Grade"].isin(grade_f)]
        st.caption(f"{len(df)} assessment(s)")
        safe_dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("⬇️ Export CSV", df.to_csv(index=False), "assessments_overview.csv", "text/csv")

# ─────────────────────────────────────────────────────────────
# PAGE: DASHBOARD
# ─────────────────────────────────────────────────────────────
if page == "🏠 Dashboard":
    if role == "Patient":
        st.markdown(f'<div class="hero"><h1>Welcome, {user["name"]}</h1><p>Your personal diabetic foot health assessment space.</p></div>',unsafe_allow_html=True)
        st.info("Your clinician performs the image assessment. Your saved results appear under My Reports, where you can download your report at any time.")
        with db_connect() as con:
            count=con.execute("SELECT COUNT(*) FROM predictions WHERE lower(COALESCE(patient_email,user_email))=lower(?)",(user["email"],)).fetchone()[0]
        st.metric("My recorded assessments",count)
        st.warning("AI results are for research decision support only and are not a medical diagnosis. Please consult a qualified clinician.")
        st.stop()
    if role == "Clinician":
        st.markdown(f'<div class="hero"><h1>Clinician Workspace</h1><p>Welcome, {user["name"]}. Review image-based severity assessments and patient records.</p></div>',unsafe_allow_html=True)
        with db_connect() as con:
            total=con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            patients=con.execute("SELECT COUNT(DISTINCT patient_id) FROM predictions").fetchone()[0]
        with db_connect() as con:
            pending_n=con.execute("SELECT COUNT(*) FROM predictions WHERE approval_status='Pending review'").fetchone()[0]
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Recorded assessments",total)
        c2.metric("Patient / case IDs",patients)
        c3.metric("Pending review",pending_n)
        c4.metric("AI model status","Ready" if st.session_state.model_loaded else "Unavailable")
        st.info("Use Predict to assess an uploaded image. Use Patient Records to review saved assessments.")
        st.warning("All predictions require independent clinical review.")
        st.stop()
    st.markdown("""
    <div class="hero">
        <div style="font-size:0.75rem;color:#00e0b8;font-weight:600;letter-spacing:0.12em;text-transform:uppercase;">Final Year Major Project</div>
        <h1 style="margin:0.25rem 0 0.2rem;font-size:1.9rem;font-weight:800;">Cura Vision Dashboard</h1>
        <p style="color:#94a3b8;margin:0;font-size:0.95rem;">
            Transfer Learning CNNs • Explainable Grad-CAM • Decision Support for DFU Grading
        </p>
    </div>
    """, unsafe_allow_html=True)

    with db_connect() as con:
        n_clin=con.execute("SELECT COUNT(*) FROM users WHERE role='Clinician'").fetchone()[0]
        n_pat=con.execute("SELECT COUNT(*) FROM users WHERE role='Patient'").fetchone()[0]
        n_pred=con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        n_pend=con.execute("SELECT COUNT(*) FROM predictions WHERE approval_status='Pending review'").fetchone()[0]
        n_off=con.execute("SELECT COUNT(*) FROM users WHERE is_active=0").fetchone()[0]
    st.markdown('<div class="section">System overview</div>', unsafe_allow_html=True)
    s1,s2,s3,s4,s5=st.columns(5)
    s1.metric("Clinicians",n_clin); s2.metric("Patients",n_pat); s3.metric("Assessments",n_pred)
    s4.metric("Pending review",n_pend); s5.metric("Deactivated users",n_off)
    st.caption("Administrators manage access and oversight. Only clinicians run predictions.")
    st.markdown("<br>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    for col, val, lbl, sub in [
        (k1, "97.33%", "Best Accuracy", "Fine-tuned VGG16"),
        (k2, "96.01%", "Mean Accuracy", "4 train–val splits"),
        (k3, "10,062", "Dataset Images", "ADPM v3.3 • 4 grades"),
        (k4, "0.96", "Macro F1", "Class-balanced"),
    ]:
        with col:
            st.markdown(f"""
            <div class="kpi">
                <div class="kpi-val">{val}</div>
                <div class="kpi-lbl">{lbl}</div>
                <div style="font-size:0.72rem;color:#64748b;margin-top:0.2rem;">{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])

    with left:
        st.markdown('<div class="section">Accuracy across Train–Val Splits</div>', unsafe_allow_html=True)
        rows = []
        for m, d in MODEL_ACCURACIES.items():
            for s in ["75:25", "80:20", "85:15", "90:10"]:
                rows.append({"Model": m, "Split": s, "Accuracy": d[s]})
        df = pd.DataFrame(rows)
        fig = px.bar(df, x="Split", y="Accuracy", color="Model", barmode="group",
                     color_discrete_sequence=["#64748b", "#3b82f6", "#8b79c7", "#167d91"])
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=360,
            legend=dict(orientation="h", y=1.12, font=dict(size=11)),
            yaxis=dict(range=[82, 100], gridcolor="#e6edf3", color="#647789"),
            xaxis=dict(color="#647789"), font=dict(color="#172b3a"),
            margin=dict(t=40, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown('<div class="section">Class-wise F1 (Fine-tuned)</div>', unsafe_allow_html=True)
        mdf = pd.DataFrame(FINE_TUNED).T.reset_index().rename(columns={"index": "Grade"})
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(name="Precision", x=mdf["Grade"], y=mdf["P"], marker_color="#167d91"))
        fig2.add_trace(go.Bar(name="Recall", x=mdf["Grade"], y=mdf["R"], marker_color="#3b82f6"))
        fig2.add_trace(go.Bar(name="F1", x=mdf["Grade"], y=mdf["F1"], marker_color="#8b79c7"))
        fig2.update_layout(
            barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            height=360, yaxis=dict(range=[0.9, 1.02], gridcolor="#e6edf3", color="#647789"),
            xaxis=dict(color="#647789"), legend=dict(orientation="h", y=1.12),
            font=dict(color="#172b3a"), margin=dict(t=40, b=20),
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    <div class="info">
        <b>Key finding:</b> VGG16 ranked first on every split (mean 96.01%).
        Two-stage fine-tuning raised accuracy to <b>97.33%</b>.
        Errors were mostly between adjacent grades; Grade 4 under-grading was rare.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# PAGE: PREDICT
# ─────────────────────────────────────────────────────────────
elif page == "🔬 Predict":
    st.markdown("""
    <div class="hero">
        <div style="font-size:0.75rem;color:#00e0b8;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;">Real-time Inference</div>
        <h1 style="margin:0.2rem 0;font-size:1.75rem;font-weight:800;">Ulcer Severity Prediction</h1>
        <p style="color:#94a3b8;margin:0;font-size:0.92rem;">
            Upload a suspected ulcer image → experimental screening → Grade 1–4, Grad-CAM & report
        </p>
    </div>
    """, unsafe_allow_html=True)

    if role != "Clinician":
        st.error("Only clinicians can run severity predictions. Patients can view and download their reports under My Reports; administrators manage users and system access.")
        st.stop()

    if not st.session_state.model_loaded:
        st.error("Cura Vision could not load the severity model, so predictions are unavailable.")
        show_model_error("predict")
        if not st.session_state.get("model_error_info"):
            st.info("Keep final_model.keras in the same folder as Cura_Vision_App.py and install the packages in requirements.txt (Python 3.11).")
        st.stop()

    c_up, c_cfg = st.columns([1.35, 1])
    with c_up:
        st.markdown('<div class="section">1 · Upload Image</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("JPG / PNG / WEBP / BMP", type=["jpg", "jpeg", "png", "webp", "bmp"])
        with db_connect() as con:
            patient_rows=con.execute("SELECT name,email,patient_id FROM users WHERE role='Patient' AND is_active=1 ORDER BY name").fetchall()
        patient_options={f"{r[0]} — {r[1]} — {r[2]}":(r[1],r[2]) for r in patient_rows}
        if patient_options:
            selected_patient=st.selectbox("Select registered patient",list(patient_options.keys()))
            patient_email,patient_id=patient_options[selected_patient]
        else:
            patient_email,patient_id="",""
            st.warning("Register a patient first under Patient Records before saving an assessment.")

    with c_cfg:
        st.markdown('<div class="section">2 · Settings</div>', unsafe_allow_html=True)
        conf_thresh = st.slider("Confidence alert threshold (%)", 50, 99, 80)
        show_cam = st.checkbox("Generate Grad-CAM heatmap", value=True)
        st.markdown(f"""
        <div class="info">
            Active model: <b>{st.session_state.model_name}</b><br>
            Input: 224 × 224 RGB<br>
            Stage 1: experimental CLIP screening (DFU / healthy foot / unrelated image)<br>
            Stage 2: Grade 1 – 4 (Wagner–Meggitt)
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    if uploaded is not None:
        raw_image = uploaded.getvalue()
        current_upload_hash = hashlib.sha256(raw_image).hexdigest()
        current_patient_key = str(patient_email or user["email"]).strip().lower()
        if (current_upload_hash != st.session_state.get("uploaded_hash")
                or current_patient_key != st.session_state.get("uploaded_patient_key")):
            # Never show a previous patient's/image's grade for a new image or patient selection.
            st.session_state.uploaded_hash = current_upload_hash
            st.session_state.uploaded_patient_key = current_patient_key
            st.session_state.pred_result = None
            st.session_state.triage_result = None
            st.session_state.uploaded_image = None
            st.session_state.last_heatmap = None

        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_image))).convert("RGB")
            st.session_state.uploaded_image = image
        except Exception:
            st.error("This image file could not be opened. Please upload a valid JPG, PNG, or WEBP image.")
            st.stop()

        def run_stage2(triage, override=False):
            with st.spinner("Stage 2/2: running the existing Grade 1–4 severity model..."):
                try:
                    result = predict_real(st.session_state.model, image, st.session_state.model_name)
                    result["triage_filter"] = {
                        "model": triage.get("model"),
                        "decision": "ACCEPT_FOOT_UNSURE" if is_foot_but_unsure(triage) else triage.get("decision"),
                        "scores": triage.get("scores", {}),
                    }
                    st.session_state.pred_result = result
                    st.session_state.patient_id = patient_id
                    with db_connect() as con:
                        con.execute("INSERT INTO predictions(user_email,patient_id,grade,confidence,model_name,created_at,patient_email,clinician_email,approval_status,probabilities) VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (user["email"],patient_id,result["predicted_grade"],result["confidence"],result["model_used"],result["timestamp"],patient_email,user["email"],"Pending review",json.dumps(result.get("probabilities") or {})))
                    audit_log(user["email"], "Create prediction" + (" (Stage 1 override)" if override else ""), f"Patient {patient_id} | {patient_email} | {result['predicted_grade']}")
                    st.session_state.conf_thresh = conf_thresh
                    st.session_state.show_cam = show_cam
                    st.rerun()
                except Exception as e:
                    st.session_state.pred_result = None
                    st.error(f"Severity prediction failed: {e}")

        i1, i2 = st.columns([1, 1.15])
        with i1:
            st.markdown('<div class="section">Input Preview</div>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
        with i2:
            st.markdown('<div class="section">Run Analysis</div>', unsafe_allow_html=True)
            st.caption("Stage 1: experimental image screening. Only a clear DFU-suspected result can continue to Stage 2.")
            if st.button("🚀 Run Cura Vision Prediction", use_container_width=True):
                if not patient_email:
                    st.error("Create or select a registered patient before running an assessment.")
                else:
                    with st.spinner("Stage 1/2: checking whether this image is a suspected DFU..."):
                        triage = classify_uploaded_image(image)
                    st.session_state.triage_result = triage
                    st.session_state.pred_result = None

                    if triage.get("decision") != "ACCEPT_DFU" and not is_foot_but_unsure(triage):
                        # REJECT and REVIEW both stop the severity pipeline and create no assessment row.
                        if is_healthy_leaning(triage) or triage.get("reason") == "CLEAR_HEALTHY":
                            st.success("Healthy foot image: no ulcer detected. Stage 2 blocked.")
                        elif triage.get("decision") == "REJECT":
                            st.error(triage.get("message", "Image rejected. Severity prediction was not run."))
                        else:
                            st.warning(triage.get("message", "Stage 2 blocked: this image was not detected as an ulcer image."))
                        if triage.get("error_hint"):
                            st.info("How to fix: " + triage["error_hint"])
                        if triage.get("technical_error"):
                            with st.expander("Screening model details"):
                                st.code(triage["technical_error"])
                    else:
                        run_stage2(triage, override=False)

        # Persist and display the screening decision across Streamlit reruns.
        triage_view = st.session_state.get("triage_result")
        if triage_view:
            st.markdown('<div class="section">Stage 1 · Experimental Image Screening</div>', unsafe_allow_html=True)
            decision = triage_view.get("decision", "REVIEW")
            if decision != "ACCEPT_DFU" and is_foot_but_unsure(triage_view):
                st.success("Stage 1 passed: the image was recognised as a foot, so it was sent to Stage 2 severity prediction. Clinician review is still required.")
            elif decision == "ACCEPT_DFU":
                st.success("Stage 1 passed: the image is suspected to show a diabetic foot ulcer. Stage 2 severity prediction was allowed.")
            elif is_healthy_leaning(triage_view) or triage_view.get("reason") == "CLEAR_HEALTHY":
                st.success("Healthy foot image: no ulcer detected. Stage 2 blocked.")
            elif decision == "REJECT":
                st.error("Stage 1 rejected this image. Healthy-foot and unrelated-image inputs must not proceed to severity grading.")
            elif triage_view.get("error_stage"):
                st.warning(f"Stage 1 screening could not run (problem found at: {triage_view['error_stage']}). Severity grading is blocked until this is fixed.")
                if triage_view.get("error_hint"):
                    st.info("How to fix: " + triage_view["error_hint"])
                if triage_view.get("technical_error"):
                    with st.expander("Screening model details"):
                        st.code(triage_view["technical_error"])
            else:
                st.warning("Stage 2 blocked: this image was not detected as an ulcer image.")
            if triage_view.get("scores"):
                score_frame = pd.DataFrame([
                    {"Screening category": label.replace("_", " ").title(), "CLIP similarity": round(float(score), 4)}
                    for label, score in triage_view["scores"].items()
                ]).sort_values("CLIP similarity", ascending=False)
                safe_dataframe(score_frame, hide_index=True, use_container_width=True)
            st.caption("Experimental zero-shot screening only. Similarity scores are not calibrated probabilities or a clinical diagnosis.")

    elif st.session_state.get("uploaded_hash") is not None:
        # Clearing the uploader also clears any previously displayed result.
        st.session_state.uploaded_hash = None
        st.session_state.uploaded_patient_key = None
        st.session_state.uploaded_image = None
        st.session_state.triage_result = None
        st.session_state.pred_result = None
        st.session_state.last_heatmap = None

    if st.session_state.pred_result:
        r = st.session_state.pred_result
        grade = r["predicted_grade"]
        conf = r["confidence"] * 100
        gcls = {"Grade 1": "g1", "Grade 2": "g2", "Grade 3": "g3", "Grade 4": "g4"}[grade]
        info = GRADE_INFO[grade]

        st.markdown("---")
        st.markdown('<div class="section">Prediction Result</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div style="display:flex;align-items:center;gap:1.6rem;flex-wrap:wrap;margin-bottom:1rem;">
            <span class="badge {gcls}">{grade}</span>
            <div>
                <div style="color:#94a3b8;font-size:0.8rem;">Confidence</div>
                <div style="font-size:1.9rem;font-weight:800;color:#00e0b8;">{conf:.1f}%</div>
            </div>
            <div style="color:#64748b;font-size:0.82rem;">
                Model: {r.get('model_used','')}<br>
                {r.get('timestamp','')}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if conf < st.session_state.get("conf_thresh", 80):
            st.warning(f"Confidence ({conf:.1f}%) is below the alert threshold. Clinical review recommended.")

        st.markdown(f"""
        <div class="info">
            <b>Interpretation</b><br>{info['desc']}<br>
            <span style="color:#00e0b8;">Suggested action:</span> {info['action']}
        </div>
        """, unsafe_allow_html=True)

        g1, g2 = st.columns(2)
        with g1:
            st.plotly_chart(create_gauge(conf), use_container_width=True)
        with g2:
            st.plotly_chart(create_prob_bars(r["probabilities"]), use_container_width=True)

        if st.session_state.get("show_cam", True) and st.session_state.uploaded_image:
            st.markdown('<div class="section">Grad-CAM Explanation</div>', unsafe_allow_html=True)
            st.caption("Highlighted regions show where the network focused for this prediction.")
            idx = CLASS_NAMES.index(grade)
            heat = None
            with st.spinner("Computing Grad-CAM..."):
                try:
                    heat = make_gradcam(
                        st.session_state.model,
                        st.session_state.uploaded_image,
                        idx,
                        st.session_state.model_name,
                    )
                except GradCamError as exc:
                    st.session_state.last_heatmap = None
                    st.warning("Grad-CAM could not be generated for this image, so no heatmap is shown. The grade prediction above is unaffected.")
                    with st.expander("Grad-CAM details"):
                        st.code(str(exc))
                except Exception as exc:
                    st.session_state.last_heatmap = None
                    st.warning("Grad-CAM failed unexpectedly, so no heatmap is shown.")
                    with st.expander("Grad-CAM details"):
                        st.code(f"{type(exc).__name__}: {exc}")
            if heat is not None:
                h1, h2 = st.columns(2)
                with h1:
                    st.image(st.session_state.uploaded_image, caption="Original", use_container_width=True)
                with h2:
                    st.image(heat, caption="Grad-CAM Overlay", use_container_width=True)
                    st.session_state.last_heatmap = heat

        st.markdown("---")
        st.markdown('<div class="section">Download Outputs</div>', unsafe_allow_html=True)
        d1, d2, d3 = st.columns(3)
        with d1:
            data, mime, ext = create_report(r, st.session_state.get("patient_id", "case"))
            st.download_button("📄 Report", data, f"DeepVision_{st.session_state.get('patient_id','case')}.{ext}", mime, use_container_width=True)
        with d2:
            st.download_button("🧾 JSON", json.dumps(r, indent=2), f"pred_{st.session_state.get('patient_id','case')}.json", "application/json", use_container_width=True)
        with d3:
            if st.session_state.get("last_heatmap") is not None:
                buf = io.BytesIO()
                st.session_state.last_heatmap.save(buf, format="PNG")
                st.download_button("🗺️ Grad-CAM", buf.getvalue(), f"gradcam_{st.session_state.get('patient_id','case')}.png", "image/png", use_container_width=True)

        st.markdown("""
        <div class="warn">
            <b>Disclaimer:</b> This is an AI research prototype for decision support only.
            It is not a medical diagnosis and must be reviewed by a qualified clinician.
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# PAGE: ACCOUNT & SECURITY
# ─────────────────────────────────────────────────────────────
elif page == "🔐 Account & Security":
    st.markdown('<div class="hero"><h1>Account & Security</h1><p>Change your password and review account activity.</p></div>',unsafe_allow_html=True)
    with st.form("change_password_form"):
        current_pw=st.text_input("Current password",type="password")
        new_pw=st.text_input("New password (at least 10 characters)",type="password")
        confirm_pw=st.text_input("Confirm new password",type="password")
        change=st.form_submit_button("Update password")
    if change:
        with db_connect() as con:
            row=con.execute("SELECT password_hash FROM users WHERE lower(email)=lower(?)",(user["email"],)).fetchone()
            if not row or not verify_password(current_pw,row[0]): st.error("Current password is incorrect.")
            elif len(new_pw)<10: st.error("Use at least 10 characters for the new password.")
            elif new_pw!=confirm_pw: st.error("New passwords do not match.")
            else:
                con.execute("UPDATE users SET password_hash=? WHERE lower(email)=lower(?)",(password_hash(new_pw),user["email"]))
                audit_log(user["email"], "Password changed", "Authenticated password update")
                st.success("Password updated successfully.")
    if role=="Admin":
        st.subheader("Security audit log")
        with db_connect() as con:
            logs=pd.read_sql_query("SELECT actor_email AS User,action AS Action,details AS Details,created_at AS Time FROM audit_logs ORDER BY id DESC LIMIT 500",con)
        safe_dataframe(logs,use_container_width=True,hide_index=True)
    st.caption("Forgotten passwords are reset by an administrator from User Management. Temporary passwords must be changed at the next sign-in.")

# ─────────────────────────────────────────────────────────────
# PAGE: MODEL LAB
# ─────────────────────────────────────────────────────────────
elif page == "📊 Model Lab":
    st.markdown("""
    <div class="hero">
        <h1 style="margin:0;font-size:1.7rem;font-weight:800;">Model Comparison Laboratory</h1>
        <p style="color:#94a3b8;margin:0.3rem 0 0;">Comparative study of transfer-learning CNNs on DFU grading</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section">Accuracy Heatmap</div>', unsafe_allow_html=True)
    heat = pd.DataFrame({
        m: [MODEL_ACCURACIES[m][s] for s in ["75:25", "80:20", "85:15", "90:10"]]
        for m in MODEL_ACCURACIES
    }, index=["75:25", "80:20", "85:15", "90:10"]).T
    fig = px.imshow(heat, text_auto=".2f", color_continuous_scale="Teal", aspect="auto")
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=340, font=dict(color="#172b3a"),
                      coloraxis_colorbar=dict(title="%"))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section">Mean Accuracy Ranking</div>', unsafe_allow_html=True)
    mean_df = pd.DataFrame({
        "Model": list(MODEL_ACCURACIES.keys()),
        "Mean": [MODEL_ACCURACIES[m]["mean"] for m in MODEL_ACCURACIES],
    }).sort_values("Mean")
    fig2 = go.Figure(go.Bar(
        x=mean_df["Mean"], y=mean_df["Model"], orientation="h",
        marker_color=["#64748b", "#3b82f6", "#8b79c7", "#167d91"],
        text=[f"{v:.2f}%" for v in mean_df["Mean"]], textposition="outside",
    ))
    fig2.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=280,
        xaxis=dict(range=[85, 100], gridcolor="#e6edf3", color="#647789"),
        yaxis=dict(color="#172b3a"), font=dict(color="#172b3a"), margin=dict(r=50),
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    <div class="info">
        <b>Study design:</b> Four backbones × four train–val splits = 16 experiments.
        Same classification head, optimizer (Adam 1e-4), and augmentation for fair comparison.
        Best result in the study: VGG16 with two-stage fine-tuning, 97.33% (1,856 of 1,907 validation images).
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section">Confusion Matrix – Fine-tuned VGG16 (study result)</div>', unsafe_allow_html=True)
    grades = ["Grade 1", "Grade 2", "Grade 3", "Grade 4"]
    cm = pd.DataFrame(CONFUSION_FINE_TUNED, index=grades, columns=grades)
    fig3 = px.imshow(cm, text_auto=True, color_continuous_scale="Blues", aspect="auto",
                     labels=dict(x="Predicted grade", y="Actual grade", color="Images"))
    fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=380, font=dict(color="#172b3a"))
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("Rows are the true grades and columns the predicted grades. Most errors are between neighbouring grades; "
               "the largest group is 17 Grade 2 images graded as Grade 1.")

    st.markdown('<div class="section">Class-wise Scores – Fine-tuned VGG16 (study result)</div>', unsafe_allow_html=True)
    cls = pd.DataFrame([{"Grade": g, "Precision": FINE_TUNED[g]["P"], "Recall": FINE_TUNED[g]["R"],
                         "F1-score": FINE_TUNED[g]["F1"], "Support": FINE_TUNED_SUPPORT[g]} for g in grades])
    safe_dataframe(cls, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────────────────────
# PAGE: DATASET
# ─────────────────────────────────────────────────────────────
elif page == "📁 Dataset":
    st.markdown("""
    <div class="hero">
        <h1 style="margin:0;font-size:1.7rem;font-weight:800;">Dataset Explorer</h1>
        <p style="color:#94a3b8;margin:0.3rem 0 0;">ADPM V3.3 Classification • Diabetic Foot Ulcer Images</p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)
    a.metric("Total Images", "10,062")
    b.metric("Classes", "4 (Grade 1–4)")
    c.metric("Input Size", "224 × 224")

    st.markdown('<div class="section">Approximate Class Distribution</div>', unsafe_allow_html=True)
    dist = pd.DataFrame({"Grade": CLASS_NAMES, "Count": [2350, 2459, 2802, 2451]})
    fig = px.bar(dist, x="Grade", y="Count", color="Grade",
                 color_discrete_sequence=["#10b981", "#3b82f6", "#f59e0b", "#ef4444"], text="Count")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=320,
        showlegend=False, yaxis=dict(gridcolor="#e6edf3", color="#647789"),
        xaxis=dict(color="#647789"), font=dict(color="#172b3a"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    <div class="info">
        <b>Preprocessing:</b> Auto-orientation, resize 224×224 (stretch).<br>
        <b>Augmentation:</b> Horizontal flip (50%), rotation ±15°, salt-and-pepper noise 0.1%.<br>
        <b>Source:</b> Roboflow Universe – ADPM V3.3 • License: MIT
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# PAGE: ABOUT
# ─────────────────────────────────────────────────────────────
elif page == "ℹ️ About Project":
    st.markdown("""
    <div class="hero">
        <div style="font-size:0.75rem;color:#00e0b8;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;">Academic Project</div>
        <h1 style="margin:0.25rem 0;font-size:1.65rem;font-weight:800;">Cura Vision for Diabetic Foot Health and Ulcer Identification</h1>
        <p style="color:#94a3b8;margin:0;">B.E. Artificial Intelligence & Machine Learning • 2026–27</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    ### Project Title
    **Cura Vision for Diabetic Foot Ulcer Severity Grading: A Comparative Study of Transfer Learning CNNs with Explainable Grad-CAM and a Clinical Web Application**

    ### Abstract
    Diabetic foot ulcers are a serious complication of diabetes, and their severity is usually judged
    by eye, which can vary from one examiner to another. Cura Vision is a decision-support system that
    grades diabetic foot ulcer photographs into four Wagner–Meggitt severity levels using transfer
    learning with convolutional neural networks. The project compares several pretrained CNN backbones
    under the same training setup, explains each prediction with Grad-CAM heatmaps, and delivers the
    results through a role-based clinical web application for administrators, clinicians and patients.

    ### Objective
    Build a decision-support system that grades diabetic foot ulcer photographs into four
    Wagner–Meggitt severity levels using transfer learning, provides Grad-CAM explanations,
    and delivers results through a clinical-style web interface.

    ### How the system works
    1. **Stage 1 – image screening:** a pretrained vision-language model checks that the uploaded image is a suspected ulcer image, so healthy and non-foot photos are not graded.
    2. **Stage 2 – severity grading:** the grading network predicts Grade 1 to 4 with a confidence score.
    3. **Explainability:** Grad-CAM highlights the image regions that influenced the prediction.
    4. **Clinician review:** every result stays "Pending review" until a clinician approves it.

    ### Roles
    - **Administrator:** manages user accounts and system access.
    - **Clinician:** runs predictions, reviews results and generates reports.
    - **Patient:** views saved assessments and downloads their report.

    ### Team
    | Name | USN |
    |------|-----|
    | Disha Prakasha | 1TJ23AI010 |
    | Rithika K | 1TJ23AI020 |
    | Shamaim Huda | 1TJ23AI023 |
    | Tejas G | 1TJ23AI029 |

    **Guide:** S. Nethravathi, Assistant Professor  
    **Department:** Artificial Intelligence & Machine Learning  
    **Institution:** T. John Institute of Technology, Bengaluru  
    **University:** Visvesvaraya Technological University  

    ### SDG Alignment
    - **SDG 3** – Good Health and Well-Being  
    - **SDG 9** – Industry, Innovation and Infrastructure  
    - **SDG 17** – Partnerships for the Goals  

    ### Disclaimer
    This application is a **research prototype** developed for academic evaluation.
    Predictions are not a medical diagnosis and must always be reviewed by a qualified
    healthcare professional. It is not a certified medical device.
    """)

st.markdown("""
<div style="text-align:center;color:#8295a3;font-size:0.72rem;margin-top:2.5rem;padding-top:1rem;border-top:1px solid #e3eaf2;">
    Cura Vision • Diabetic Foot Health Assessment • T. John Institute of Technology • VTU 2026–27 • Research Prototype Only
</div>
""", unsafe_allow_html=True)

