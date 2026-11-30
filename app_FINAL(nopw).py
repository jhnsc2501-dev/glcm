"""
NeuroScan AI — Brain Tumor Classification App
Clean professional UI · One-click access · News center

Author  : JIHAN SUCI ANANDA
Date    : 2025
Version : 3.1
"""

import os
import re
import html
import pickle
from datetime import datetime
from email.utils import parsedate_to_datetime

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import feedparser
import streamlit as st
from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="NeuroScan AI — Brain Tumor Classifier",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== SESSION STATE ====================
for key, default in {
    "logged_in": False,
    "username": "",
    "current_page": "home",
    "show_developer_page": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ==================== CONFIG ====================
APP_VERSION   = "3.2"
DEFAULT_MODEL = "brain_tumor_BEST_bundle.sav"

try:
    GNEWS_API_KEY = st.secrets["GNEWS_API_KEY"]
except Exception:
    GNEWS_API_KEY = "7080dd29ec8c97ee8fcd55adf2aa3817"  # pindahkan ke .streamlit/secrets.toml
GNEWS_BASE    = "https://gnews.io/api/v4/search"
NEWS_QUERIES  = ["brain tumor", "glioma treatment", "meningioma", "neuro-oncology", "brain cancer research"]
RSS_FEEDS     = {
    "ScienceDaily · Brain Tumor": "https://www.sciencedaily.com/rss/health_medicine/brain_tumor.xml",
    "ScienceDaily · Health":      "https://www.sciencedaily.com/rss/top/health.xml",
}

CLASS_NAMES  = ["Glioma Tumor", "Meningioma Tumor", "No Tumor", "Pituitary Tumor"]
CLASS_COLORS = {
    "Glioma Tumor":     "#B42318",
    "Meningioma Tumor": "#1D4ED8",
    "No Tumor":         "#067647",
    "Pituitary Tumor":  "#B54708",
}
CLASS_DESC = {
    "Glioma Tumor":     "Tumor yang berasal dari sel glial otak.",
    "Meningioma Tumor": "Tumor yang tumbuh dari meninges, selaput pelindung otak.",
    "No Tumor":         "Tidak terdeteksi pola tumor pada citra.",
    "Pituitary Tumor":  "Tumor pada kelenjar hipofisis.",
}

# ==================== CSS ====================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg: #F7F8FA;
    --surface: #FFFFFF;
    --border: #E4E7EC;
    --text: #101828;
    --text-2: #475467;
    --text-3: #98A2B3;
    --primary: #0F4C81;
    --primary-dark: #0B3A63;
    --primary-soft: #EEF4FB;
}

html, body, .stApp, [class*="css"], button, input, textarea, select {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.stApp { background: var(--bg); color: var(--text); }
#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"] { display: none !important; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.25rem; padding-bottom: 3rem; max-width: 1180px; }

h1, h2, h3, h4 { color: var(--text); letter-spacing: -0.01em; }
p, li, label { color: var(--text-2); }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--border); }
[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 8px; font-weight: 500; font-size: 0.92rem;
    padding: 0.55rem 1rem; border: 1px solid #D0D5DD;
    background: var(--surface); color: #344054; box-shadow: none;
    transition: background .15s ease, border-color .15s ease, color .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--primary); color: var(--primary); background: var(--primary-soft);
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
    background: var(--primary); color: #FFFFFF; border-color: var(--primary);
}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
    background: var(--primary-dark); border-color: var(--primary-dark); color: #FFFFFF;
}

.stButton > button p, .stDownloadButton > button p { color: inherit !important; font-weight: 500; }

/* Sidebar nav buttons: left aligned */
[data-testid="stSidebar"] .stButton > button { justify-content: flex-start; text-align: left; padding-left: 0.75rem; }
[data-testid="stSidebar"] .stButton > button > div { justify-content: flex-start; width: 100%; }
[data-testid="stSidebar"] .stButton > button p { text-align: left; }
[data-testid="stSidebar"] .stButton > button[kind="secondary"] { border-color: transparent; background: transparent; }
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover { background: #F2F4F7; color: var(--text); border-color: transparent; }

/* Bordered containers as cards */
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--surface); border-radius: 12px; }

/* Sidebar spacing */
[data-testid="stSidebarUserContent"] { padding: 1.25rem 1.25rem 2rem 1.25rem !important; }

/* ---------- Force light widgets (aman walau tema Streamlit gelap) ---------- */
.stApp [data-testid="stWidgetLabel"] p, .stApp label p { color: var(--text-2) !important; }
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p { color: var(--text-3) !important; }
.stApp [data-testid="stMarkdownContainer"] strong { color: var(--text); }

/* Selectbox */
.stApp [data-baseweb="select"] > div {
    background: var(--surface) !important; border: 1px solid #D0D5DD !important;
    border-radius: 8px !important; color: var(--text) !important;
}
.stApp [data-baseweb="select"] * { color: var(--text) !important; }
.stApp [data-baseweb="select"] svg { fill: var(--text-2) !important; }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] {
    background: var(--surface) !important; color: var(--text) !important;
}
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: var(--primary-soft) !important; }
/* Selectbox versi Streamlit baru (tanpa data-baseweb) */
.stApp [data-testid="stSelectbox"] div:has(input) {
    background: var(--surface) !important; color: var(--text) !important; border-color: #D0D5DD !important;
}
.stApp [data-testid="stSelectbox"] input,
.stApp [data-testid="stSelectbox"] div:has(input) * { color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; }
.stApp [data-testid="stSelectbox"] svg { fill: var(--text-2) !important; color: var(--text-2) !important; }
[role="listbox"], [role="listbox"] [role="option"] { background: var(--surface) !important; color: var(--text) !important; }
[role="listbox"] [role="option"]:hover, [role="listbox"] [role="option"][aria-selected="true"] { background: var(--primary-soft) !important; }

/* Card container (st.container dengan key "card...") */
.stApp [class*="st-key-card"] {
    background: var(--surface) !important; border: 1px solid var(--border) !important;
    border-radius: 12px !important; padding: 1.25rem !important;
}

/* Tabel ekspor: hilangkan border bawaan markdown */
.stApp .data-table, .stApp .data-table thead, .stApp .data-table tr { border: none !important; }
.stApp .data-table th, .stApp .data-table td { border-left: none !important; border-right: none !important; border-top: none !important; }

/* Text input */
.stApp .stTextInput input {
    background: var(--surface) !important; color: var(--text) !important;
    border-radius: 8px !important; -webkit-text-fill-color: var(--text) !important;
}
.stApp .stTextInput [data-baseweb="input"] { background: var(--surface) !important; border-color: #D0D5DD !important; }

/* File uploader */
.stApp [data-testid="stFileUploader"] section,
.stApp [data-testid="stFileUploaderDropzone"] {
    background: var(--surface) !important; border: 1px dashed #C4CBD6 !important;
    border-radius: 10px !important; padding: 1.1rem 1.25rem !important;
}
.stApp [data-testid="stFileUploader"] button,
.stApp [data-testid="stFileUploaderDropzone"] button {
    background: var(--surface) !important; color: #344054 !important;
    border: 1px solid #D0D5DD !important; border-radius: 8px !important; font-weight: 500 !important;
}
.stApp [data-testid="stFileUploader"] button:hover { border-color: var(--primary) !important; color: var(--primary) !important; }
.stApp [data-testid="stFileUploader"] button * { color: inherit !important; fill: currentColor !important; }
.stApp [data-testid="stFileUploaderDropzoneInstructions"] *,
.stApp [data-testid="stFileUploader"] small { color: var(--text-3) !important; }
.stApp [data-testid="stFileUploaderFile"] * { color: var(--text) !important; }
.stApp [data-testid="stFileUploaderFile"] small { color: var(--text-3) !important; }

/* Expander */
.stApp [data-testid="stExpander"] details {
    background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 8px !important;
}
.stApp [data-testid="stExpander"] summary, .stApp [data-testid="stExpander"] summary * { color: var(--text) !important; }
.stApp [data-testid="stExpander"] summary:hover { background: #F9FAFB !important; }
.stApp [data-testid="stExpander"] p { color: var(--text-2) !important; font-size: 0.85rem; }

/* Alerts */
.stApp [data-testid="stAlert"] { border-radius: 8px; }
.stApp [data-testid="stAlertContainer"] { background: #F5F8FC !important; border: 1px solid #D5E2F0 !important; }
.stApp [data-testid="stAlertContainer"] p { color: #1F3B57 !important; }

/* Progress text, divider */
.stApp [data-testid="stProgress"] p { color: var(--text-2) !important; }
.stApp hr { border-color: var(--border) !important; }

/* Image caption */
.stApp [data-testid="stImageCaption"], .stApp [data-testid="caption"] { color: var(--text-3) !important; }

/* Progress */
.stProgress > div > div > div > div { background: var(--primary); }

/* ---------- Components ---------- */
.page-header { margin-bottom: 1.75rem; }
.page-header .eyebrow {
    font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--primary); margin-bottom: 0.4rem;
}
.page-header h1 { font-size: 1.75rem; font-weight: 700; margin: 0 0 0.35rem 0; padding: 0; }
.page-header p  { font-size: 0.98rem; margin: 0; color: var(--text-2); }

.section-title {
    font-size: 0.8rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
    color: var(--text-3); margin: 1.75rem 0 0.75rem 0;
}

.brand { display: flex; align-items: center; gap: 0.6rem; margin-bottom: 1.25rem; }
.brand-mark {
    width: 34px; height: 34px; border-radius: 8px; background: var(--primary);
    display: flex; align-items: center; justify-content: center;
    color: #fff; font-weight: 700; font-size: 0.85rem; letter-spacing: 0.02em;
}
.brand-name { font-weight: 700; color: var(--text); font-size: 1rem; line-height: 1.1; }
.brand-sub  { font-size: 0.75rem; color: var(--text-3); }

.user-chip {
    display: flex; align-items: center; gap: 0.55rem;
    padding: 0.55rem 0.7rem; border: 1px solid var(--border); border-radius: 10px;
    margin-bottom: 1rem; background: #FCFCFD;
}
.user-chip .avatar {
    width: 28px; height: 28px; border-radius: 50%; background: var(--primary-soft);
    color: var(--primary); font-weight: 600; font-size: 0.75rem;
    display: flex; align-items: center; justify-content: center;
}
.user-chip .name { font-size: 0.85rem; font-weight: 600; color: var(--text); }
.user-chip .role { font-size: 0.72rem; color: var(--text-3); }

.nav-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--text-3); margin: 0.5rem 0 0.4rem 0.2rem;
}

/* Login */
.login-wrap { text-align: center; padding: 1.25rem 0.5rem 0.5rem 0.5rem; }
.login-wrap .brand-mark { width: 52px; height: 52px; border-radius: 12px; font-size: 1.1rem; margin: 0 auto 1.1rem auto; }
.login-wrap h1 { font-size: 1.6rem; font-weight: 700; margin: 0 0 0.35rem 0; padding: 0; }
.login-wrap p  { font-size: 0.95rem; color: var(--text-2); margin: 0 0 1.5rem 0; line-height: 1.55; }
.login-features { text-align: left; border-top: 1px solid var(--border); margin-top: 1.25rem; padding: 1.1rem 0.25rem 0.75rem 0.25rem; }
.login-features div { font-size: 0.86rem; color: var(--text-2); padding: 0.25rem 0; display: flex; gap: 0.6rem; }
.login-features span.dot { width: 6px; height: 6px; border-radius: 50%; background: var(--primary); margin-top: 0.5rem; flex-shrink: 0; }
.footnote { text-align: center; font-size: 0.78rem; color: var(--text-3); margin-top: 1rem; line-height: 1.5; }

/* News */
.news-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 1.1rem 1.25rem; margin-bottom: 0.85rem; transition: border-color .15s ease, box-shadow .15s ease;
}
.news-card:hover { border-color: #C7D2E0; box-shadow: 0 2px 8px rgba(16,24,40,0.05); }
.news-meta { display: flex; justify-content: space-between; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem; }
.pill {
    display: inline-block; font-size: 0.72rem; font-weight: 500; color: var(--primary);
    background: var(--primary-soft); padding: 2px 9px; border-radius: 999px;
}
.news-date { font-size: 0.75rem; color: var(--text-3); white-space: nowrap; }
.news-title { font-size: 1rem; font-weight: 600; color: var(--text); line-height: 1.45; margin: 0 0 0.4rem 0; }
.news-desc  { font-size: 0.87rem; color: var(--text-2); line-height: 1.6; margin: 0 0 0.6rem 0; }
.news-link  { font-size: 0.84rem; font-weight: 500; color: var(--primary) !important; text-decoration: none; }
.news-link:hover { text-decoration: underline; }
.meta-bar {
    font-size: 0.8rem; color: var(--text-3); padding: 0.55rem 0.9rem;
    border: 1px solid var(--border); border-radius: 8px; background: var(--surface); margin: 0.5rem 0 1.5rem 0;
}
.col-title { font-size: 0.95rem; font-weight: 600; color: var(--text); margin: 0 0 0.8rem 0; }

/* Metrics */
.grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem; }
@media (max-width: 900px) { .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.metric {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 1rem 1.15rem; box-shadow: inset 0 3px 0 var(--c);
    display: flex; flex-direction: column; height: 100%; box-sizing: border-box;
}
.metric .card-title { font-size: 0.95rem; font-weight: 600; color: var(--text); margin: 0.2rem 0 0.35rem 0; }
.metric .card-desc  { font-size: 0.83rem; color: var(--text-2); line-height: 1.5; }

.table-wrap { border: 1px solid var(--border); border-radius: 10px; overflow-x: auto; background: var(--surface); margin-bottom: 1rem; }
.data-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
.data-table th { background: #F9FAFB; color: var(--text-2); font-weight: 600; text-align: left !important;
                 padding: 0.6rem 0.9rem; border-bottom: 1px solid var(--border); white-space: nowrap; }
.data-table td { color: var(--text); padding: 0.55rem 0.9rem; border-bottom: 1px solid #F2F4F7; white-space: nowrap; }
.data-table tr:last-child td { border-bottom: none; }
.metric .label { font-size: 0.78rem; font-weight: 500; color: var(--text-2); }
.metric .value { font-size: 1.75rem; font-weight: 700; color: var(--text); line-height: 1.2; margin-top: 0.2rem; }

/* Result */
.badge {
    display: inline-block; font-size: 0.82rem; font-weight: 600; padding: 4px 12px;
    border-radius: 999px; color: var(--c); background: color-mix(in srgb, var(--c) 10%, white);
    border: 1px solid color-mix(in srgb, var(--c) 25%, white);
}
.kv { display: grid; grid-template-columns: 130px 1fr; row-gap: 0.55rem; font-size: 0.9rem; margin: 0.25rem 0 0.75rem 0; }
.kv .k { color: var(--text-3); }
.kv .v { color: var(--text); font-weight: 500; }
.disclaimer {
    font-size: 0.8rem; color: #93370D; background: #FFFAEB; border: 1px solid #FEDF89;
    border-radius: 8px; padding: 0.6rem 0.9rem; margin: 0.25rem 0 1.25rem 0;
}

/* Developer */
.dev-head { display: flex; align-items: center; gap: 1.1rem; padding: 0.5rem 0 1rem 0; }
.dev-avatar {
    width: 72px; height: 72px; border-radius: 50%; background: var(--primary);
    color: #fff; font-weight: 700; font-size: 1.4rem; display: flex; align-items: center; justify-content: center;
}
.dev-name { font-size: 1.3rem; font-weight: 700; color: var(--text); }
.dev-role { font-size: 0.92rem; color: var(--text-2); }
.skill {
    display: inline-block; font-size: 0.8rem; color: #344054; background: #F2F4F7;
    border: 1px solid var(--border); padding: 3px 10px; border-radius: 6px; margin: 0 0.35rem 0.4rem 0;
}
.app-footer { text-align: center; font-size: 0.78rem; color: var(--text-3); margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid var(--border); }
.app-footer a { color: var(--text-2); }
</style>
""", unsafe_allow_html=True)


# ==================== UI HELPERS ====================
def page_header(eyebrow, title, subtitle=""):
    st.markdown(f"""
    <div class="page-header">
        <div class="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        {f'<p>{subtitle}</p>' if subtitle else ''}
    </div>
    """, unsafe_allow_html=True)


def section_title(text):
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def clean_text(s, limit=None):
    s = html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()
    if limit and len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0] + "…"
    return html.escape(s)


# ==================== MODEL ====================
def resolve_model_path(model_path):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    for candidate in [model_path,
                      os.path.join(base_dir, model_path),
                      os.path.join(base_dir, os.path.basename(model_path))]:
        if os.path.exists(candidate):
            return candidate
    return None


@st.cache_resource
def load_model(model_path):
    resolved = resolve_model_path(model_path)
    if resolved is None:
        return None
    try:
        with open(resolved, "rb") as f:
            obj = pickle.load(f)
    except Exception:
        try:
            import joblib
            obj = joblib.load(resolved)
        except Exception as e:
            st.error(f"Gagal memuat model: {e}")
            return None
    return unwrap_bundle(obj)


def unwrap_bundle(obj):
    """Terima model biasa atau bundle dict {'model', 'scaler', 'label_encoder' / 'class_names', ...}."""
    if not isinstance(obj, dict):
        return {"model": obj, "scaler": None, "classes": None}
    model = obj.get("model") or obj.get("classifier") or obj.get("clf") \
        or next((v for v in obj.values() if hasattr(v, "predict_proba")), None)
    scaler = obj.get("scaler") or obj.get("preprocessor")
    classes = None
    le = obj.get("label_encoder") or obj.get("encoder")
    if le is not None and hasattr(le, "classes_"):
        classes = [str(c) for c in le.classes_]
    for k in ("class_names", "classes", "labels"):
        if classes is None and isinstance(obj.get(k), (list, tuple)):
            classes = [str(c) for c in obj[k]]
    return {"model": model, "scaler": scaler, "classes": classes}


def normalize_class_name(name):
    n = str(name).lower().replace("_", " ").replace("-", " ")
    if "glioma" in n:     return "Glioma Tumor"
    if "meningioma" in n: return "Meningioma Tumor"
    if "pituitary" in n:  return "Pituitary Tumor"
    if "no" in n or "normal" in n or "notumor" in n.replace(" ", ""): return "No Tumor"
    return None


def extract_glcm_features(image, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    try:
        img = cv2.resize(image, (128, 128))
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        glcm = graycomatrix(img, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
        features = {}
        for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
            v = graycoprops(glcm, prop)
            features[f"{prop}_mean"]  = np.mean(v)
            features[f"{prop}_std"]   = np.std(v)
            features[f"{prop}_range"] = np.ptp(v)
        return features
    except Exception as e:
        st.error(f"Gagal ekstraksi fitur GLCM: {e}")
        return None


def predict_image(image, model):
    try:
        if isinstance(image, Image.Image):
            image = np.array(image.convert("RGB"))
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        features = extract_glcm_features(image)
        if features is None:
            return None, None, None
        fa = np.array(list(features.values())).reshape(1, -1)
        if model["scaler"] is not None:
            fa = model["scaler"].transform(fa)
        clf  = model["model"]
        prob = clf.predict_proba(fa)[0]

        # Urutan kelas: dari bundle > dari model.classes_ (jika string) > default
        labels = model["classes"]
        if labels is None and hasattr(clf, "classes_") and isinstance(clf.classes_[0], str):
            labels = list(clf.classes_)
        if labels is not None:
            names = [normalize_class_name(c) or CLASS_NAMES[i] for i, c in enumerate(labels)]
        else:
            names = [CLASS_NAMES[int(c)] for c in getattr(clf, "classes_", range(len(prob)))]

        prob_dict = {c: 0.0 for c in CLASS_NAMES}
        for n, p in zip(names, prob):
            prob_dict[n] += float(p)
        pred = max(prob_dict, key=prob_dict.get)
        return pred, prob_dict[pred], prob_dict
    except Exception as e:
        st.error(f"Gagal melakukan prediksi: {e}")
        return None, None, None


def create_probability_chart(probabilities):
    df = pd.DataFrame({"Class": list(probabilities.keys()),
                       "Prob": [p * 100 for p in probabilities.values()]}).sort_values("Prob")
    fig = go.Figure(go.Bar(
        x=df["Prob"], y=df["Class"], orientation="h",
        marker=dict(color=[CLASS_COLORS.get(c, "#0F4C81") for c in df["Class"]]),
        text=[f"{p:.1f}%" for p in df["Prob"]], textposition="outside",
        textfont=dict(color="#344054", size=12),
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
    ))
    fig.update_layout(
        height=220, margin=dict(l=0, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color="#475467"),
        showlegend=False, bargap=0.45,
    )
    fig.update_xaxes(range=[0, 112], showgrid=True, gridcolor="#EAECF0", zeroline=False,
                     ticksuffix="%", tickfont=dict(color="#98A2B3"))
    fig.update_yaxes(showgrid=False, tickfont=dict(color="#344054"))
    return fig


# ==================== NEWS ====================
@st.cache_data(ttl=3600)
def fetch_gnews(query, max_results=6):
    if not GNEWS_API_KEY:
        return []
    try:
        r = requests.get(GNEWS_BASE, params={
            "q": query, "lang": "en", "max": max_results,
            "sortby": "publishedAt", "apikey": GNEWS_API_KEY,
        }, timeout=10)
        r.raise_for_status()
        return r.json().get("articles", [])
    except Exception:
        return []


@st.cache_data(ttl=3600)
def fetch_rss(feed_name, url, max_results=5):
    try:
        feed = feedparser.parse(url)
        return [{
            "title":       e.get("title", ""),
            "description": e.get("summary", ""),
            "url":         e.get("link", "#"),
            "source":      {"name": feed_name},
            "publishedAt": e.get("published", ""),
        } for e in feed.entries[:max_results]]
    except Exception:
        return []


def format_date(s):
    if not s:
        return ""
    for parser in (lambda x: datetime.strptime(x[:19], "%Y-%m-%dT%H:%M:%S"),
                   parsedate_to_datetime):
        try:
            return parser(s).strftime("%d %b %Y")
        except Exception:
            continue
    return s[:16]


def render_news_card(article):
    title  = clean_text(article.get("title", "Tanpa judul"))
    desc   = clean_text(article.get("description", ""), limit=220)
    url    = html.escape(article.get("url", "#"), quote=True)
    source = clean_text(article.get("source", {}).get("name", "Unknown"))
    date   = format_date(article.get("publishedAt", ""))
    st.markdown(f"""
    <div class="news-card">
        <div class="news-meta">
            <span class="pill">{source}</span>
            <span class="news-date">{date}</span>
        </div>
        <div class="news-title">{title}</div>
        {f'<div class="news-desc">{desc}</div>' if desc else ''}
        <a class="news-link" href="{url}" target="_blank" rel="noopener">Baca selengkapnya &rarr;</a>
    </div>
    """, unsafe_allow_html=True)


# ==================== PAGES ====================
def login_page():
    st.markdown("<div style='height:6vh'></div>", unsafe_allow_html=True)
    _, col, _ = st.columns([1, 1.15, 1])
    with col:
        with st.container(border=True, key="card_login"):
            st.markdown("""
            <div class="login-wrap">
                <div class="brand-mark">NS</div>
                <h1>NeuroScan AI</h1>
                <p>Sistem klasifikasi tumor otak dari citra MRI berbasis fitur tekstur GLCM dan Random Forest.</p>
            </div>
            """, unsafe_allow_html=True)

            if st.button("Masuk ke aplikasi", type="primary", use_container_width=True):
                st.session_state.logged_in    = True
                st.session_state.username     = "Guest"
                st.session_state.current_page = "home"
                st.rerun()

            st.markdown("""
            <div class="login-features">
                <div><span class="dot"></span>Klasifikasi 4 kelas: glioma, meningioma, pituitary, normal</div>
                <div><span class="dot"></span>Analisis batch beberapa citra sekaligus</div>
                <div><span class="dot"></span>Laporan hasil dalam format CSV</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="footnote">
            Hasil analisis bersifat pendukung dan tidak menggantikan diagnosis dokter.
        </div>
        """, unsafe_allow_html=True)


def home_page():
    page_header("Beranda", "Berita & Riset Neuro-Onkologi",
                "Kumpulan berita dan publikasi terbaru seputar tumor otak.")

    cq, cs, cb = st.columns([3, 2, 1])
    with cq:
        selected_query = st.selectbox("Topik", NEWS_QUERIES)
    with cs:
        source_mode = st.selectbox("Sumber", ["Semua sumber", "GNews (berita)", "ScienceDaily (riset)"])
    with cb:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        if st.button("Muat ulang", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    st.markdown(f"""
    <div class="meta-bar">
        Diperbarui {datetime.now().strftime('%d %b %Y, %H:%M')} &nbsp;·&nbsp; Data di-cache selama 1 jam
    </div>
    """, unsafe_allow_html=True)

    show_g = source_mode in ["Semua sumber", "GNews (berita)"]
    show_r = source_mode in ["Semua sumber", "ScienceDaily (riset)"]

    if source_mode == "Semua sumber":
        cl, cr = st.columns(2, gap="large")
    else:
        cl = cr = st.container()

    if show_g:
        with cl:
            st.markdown('<div class="col-title">Berita terkini</div>', unsafe_allow_html=True)
            with st.spinner("Memuat berita..."):
                arts = fetch_gnews(selected_query, max_results=6 if source_mode == "Semua sumber" else 10)
            if arts:
                for a in arts:
                    render_news_card(a)
            else:
                st.info("Berita belum tersedia. Kuota GNews mungkin habis — coba topik lain atau muat ulang nanti.")

    if show_r:
        with cr:
            st.markdown('<div class="col-title">Riset ilmiah</div>', unsafe_allow_html=True)
            all_rss = []
            with st.spinner("Memuat publikasi..."):
                for name, url in RSS_FEEDS.items():
                    all_rss.extend(fetch_rss(name, url, max_results=4))
            if all_rss:
                for a in all_rss:
                    render_news_card(a)
            else:
                st.info("Feed riset belum dapat dimuat.")

    st.markdown("""
    <div class="app-footer">
        Sumber: <a href="https://gnews.io" target="_blank">GNews</a> dan
        <a href="https://www.sciencedaily.com/news/health_medicine/brain_tumor/" target="_blank">ScienceDaily</a>.
        Konten untuk keperluan informasi dan edukasi.
    </div>
    """, unsafe_allow_html=True)


# ==================== EXCEL REPORT ====================
def build_excel_report(results, model_name, run_time):
    """Laporan .xlsx: sheet Ringkasan + sheet Detail (dengan thumbnail citra)."""
    from io import BytesIO
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.formatting.rule import DataBarRule
    from openpyxl.utils import get_column_letter

    NAVY, GRAY, LINE = "0F4C81", "475467", "E4E7EC"
    TINT = {"Glioma Tumor": "FEE4E2", "Meningioma Tumor": "DBEAFE",
            "No Tumor": "DCFAE6", "Pituitary Tumor": "FEF0C7"}
    FONT = "Calibri"

    f_title  = Font(name=FONT, size=16, bold=True, color="101828")
    f_sub    = Font(name=FONT, size=10, color=GRAY)
    f_head   = Font(name=FONT, size=10, bold=True, color="FFFFFF")
    f_label  = Font(name=FONT, size=10, color=GRAY)
    f_body   = Font(name=FONT, size=10, color="101828")
    f_bold   = Font(name=FONT, size=10, bold=True, color="101828")
    f_note   = Font(name=FONT, size=9, italic=True, color="93370D")
    fill_head = PatternFill("solid", fgColor=NAVY)
    fill_zebra = PatternFill("solid", fgColor="F9FAFB")
    thin   = Side(style="thin", color=LINE)
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    left   = Alignment(horizontal="left", vertical="center", wrap_text=True)

    wb = Workbook()

    # ---------------- Sheet 1: Ringkasan ----------------
    ws = wb.active
    ws.title = "Ringkasan"
    ws.sheet_view.showGridLines = False
    ws.column_dimensions["A"].width = 2
    for col, w in zip("BCDE", [26, 14, 14, 52]):
        ws.column_dimensions[col].width = w

    ws["B2"] = "NeuroScan AI — Laporan Analisis MRI Otak"; ws["B2"].font = f_title
    ws["B3"] = "Klasifikasi tumor otak berbasis fitur tekstur GLCM"; ws["B3"].font = f_sub

    meta = [("Tanggal analisis", run_time.strftime("%d %B %Y, %H:%M")),
            ("Model", model_name),
            ("Jumlah citra", len(results))]
    for i, (k, v) in enumerate(meta, start=5):
        ws.cell(row=i, column=2, value=k).font = f_label
        c = ws.cell(row=i, column=3, value=v); c.font = f_bold; c.alignment = Alignment(horizontal="left")

    hr = 9
    for j, h in enumerate(["Kelas", "Jumlah", "Persentase", "Keterangan"], start=2):
        c = ws.cell(row=hr, column=j, value=h)
        c.font, c.fill, c.alignment, c.border = f_head, fill_head, center if j in (3, 4) else left, border
    ws.row_dimensions[hr].height = 22

    n = len(results)
    for i, cls in enumerate(CLASS_NAMES, start=hr + 1):
        ws.cell(row=i, column=2, value=cls)
        ws.cell(row=i, column=3, value=f'=COUNTIF(Detail!$D$6:$D${5 + n},B{i})')
        ws.cell(row=i, column=4, value=f'=IF(SUM($C${hr+1}:$C${hr+4})=0,0,C{i}/SUM($C${hr+1}:$C${hr+4}))')
        ws.cell(row=i, column=5, value=CLASS_DESC[cls])
        for j in range(2, 6):
            c = ws.cell(row=i, column=j)
            c.font, c.border = f_body, border
            c.alignment = center if j in (3, 4) else Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)
        ws.cell(row=i, column=2).fill = PatternFill("solid", fgColor=TINT[cls])
        ws.cell(row=i, column=2).font = Font(name=FONT, size=10, bold=True,
                                            color=CLASS_COLORS[cls].lstrip("#"))
        ws.cell(row=i, column=4).number_format = "0.0%"
        ws.row_dimensions[i].height = 20

    tr = hr + 5
    ws.cell(row=tr, column=2, value="Total").font = f_bold
    ws.cell(row=tr, column=3, value=f"=SUM(C{hr+1}:C{hr+4})").font = f_bold
    ws.cell(row=tr, column=4, value=f"=SUM(D{hr+1}:D{hr+4})").font = f_bold
    ws.cell(row=tr, column=4).number_format = "0.0%"
    for j in range(2, 6):
        c = ws.cell(row=tr, column=j)
        c.border = Border(top=Side(style="medium", color=NAVY), bottom=thin)
        c.alignment = center if j in (3, 4) else left

    ws.cell(row=tr + 2, column=2,
            value="Catatan: hasil ini merupakan alat bantu skrining dan tidak menggantikan "
                  "diagnosis oleh dokter spesialis.").font = f_note
    ws.merge_cells(start_row=tr + 2, start_column=2, end_row=tr + 2, end_column=5)
    ws.cell(row=tr + 2, column=2).alignment = left
    ws.row_dimensions[tr + 2].height = 28

    # ---------------- Sheet 2: Detail ----------------
    wd = wb.create_sheet("Detail")
    wd.sheet_view.showGridLines = False
    headers = ["No", "Citra", "Nama File", "Prediksi", "Confidence",
               "Prob. Glioma", "Prob. Meningioma", "Prob. No Tumor", "Prob. Pituitary"]
    widths  = [6, 16, 30, 20, 14, 14, 17, 15, 15]
    for i, w in enumerate(widths, start=1):
        wd.column_dimensions[get_column_letter(i)].width = w

    wd["A1"] = "Detail Hasil Analisis per Citra"; wd["A1"].font = f_title
    wd["A2"] = f"{run_time.strftime('%d %B %Y, %H:%M')}  ·  Model: {model_name}  ·  {n} citra"
    wd["A2"].font = f_sub
    wd["A3"] = "Probabilitas tertinggi per baris dicetak tebal."; wd["A3"].font = Font(name=FONT, size=9, color="98A2B3")

    HR = 5
    for j, h in enumerate(headers, start=1):
        c = wd.cell(row=HR, column=j, value=h)
        c.font, c.fill, c.alignment, c.border = f_head, fill_head, center, border
    wd.row_dimensions[HR].height = 30

    THUMB = 96  # px
    for k, r in enumerate(results, start=1):
        row = HR + k
        wd.row_dimensions[row].height = THUMB * 0.75 + 8  # px -> pt
        probs = [r["probabilities"][c] for c in CLASS_NAMES]
        values = [k, None, r["filename"], r["predicted_class"], float(r["confidence"])] + [float(p) for p in probs]
        for j, v in enumerate(values, start=1):
            c = wd.cell(row=row, column=j, value=v)
            c.font, c.border = f_body, border
            c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1) if j == 3 else center
            if k % 2 == 0:
                c.fill = fill_zebra
            if j >= 5:
                c.number_format = "0.00%"

        pc = wd.cell(row=row, column=4)
        pc.fill = PatternFill("solid", fgColor=TINT[r["predicted_class"]])
        pc.font = Font(name=FONT, size=10, bold=True, color=CLASS_COLORS[r["predicted_class"]].lstrip("#"))
        wd.cell(row=row, column=5).font = f_bold
        top = 6 + int(np.argmax(probs))
        wd.cell(row=row, column=top).font = f_bold

        # Thumbnail
        try:
            im = r["image"].convert("RGB")
            im.thumbnail((THUMB, THUMB))
            buf = BytesIO(); im.save(buf, format="PNG"); buf.seek(0)
            xl_img = XLImage(buf)
            # Posisikan di tengah sel (kolom B lebar ~117 px)
            from openpyxl.drawing.spreadsheet_drawing import OneCellAnchor, AnchorMarker
            from openpyxl.drawing.xdr import XDRPositiveSize2D
            EMU = 9525
            off_x = max(0, (117 - im.width) // 2) * EMU
            off_y = 4 * EMU
            xl_img.anchor = OneCellAnchor(
                _from=AnchorMarker(col=1, colOff=off_x, row=row - 1, rowOff=off_y),
                ext=XDRPositiveSize2D(im.width * EMU, im.height * EMU),
            )
            wd.add_image(xl_img)
        except Exception:
            wd.cell(row=row, column=2, value="(gagal)")

    last = HR + n
    if n:
        wd.conditional_formatting.add(
            f"E{HR+1}:E{last}",
            DataBarRule(start_type="num", start_value=0, end_type="num", end_value=1, color="8FB3D9"),
        )
    wd.freeze_panes = f"C{HR+1}"
    wd.auto_filter.ref = f"A{HR}:{get_column_letter(len(headers))}{last}"

    # Print setup
    for sheet in (ws, wd):
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_margins.left = sheet.page_margins.right = 0.4
        sheet.oddFooter.center.text = "NeuroScan AI · Halaman &P dari &N"
    wd.print_title_rows = f"{HR}:{HR}"

    out = BytesIO()
    wb.save(out)
    return out.getvalue()


def main_app():
    page_header("Analisis", "Klasifikasi MRI Otak",
                "Unggah citra MRI untuk mendeteksi jenis tumor menggunakan fitur GLCM dan Random Forest.")

    # ---- Sidebar: model settings ----
    with st.sidebar:
        st.markdown('<div class="nav-label">Model</div>', unsafe_allow_html=True)
        base_dir  = os.path.dirname(os.path.abspath(__file__))
        sav_files = []
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in ["__pycache__", ".git", "venv", ".venv"]]
            for f in files:
                if f.endswith((".sav", ".pkl")):
                    sav_files.append(os.path.relpath(os.path.join(root, f), base_dir))

        if sav_files:
            sav_files.sort()
            names = [os.path.basename(p) for p in sav_files]
            if DEFAULT_MODEL in names:
                default_idx = names.index(DEFAULT_MODEL)
            else:
                default_idx = next((i for i, n in enumerate(names) if "best" in n.lower()), 0)
            model_path = st.selectbox("File model", sav_files, index=default_idx,
                                      label_visibility="collapsed")
        else:
            st.warning("File model (.sav / .pkl) tidak ditemukan.")
            model_path = st.text_input("Path model", value="brain_tumor_rf_glcm_model.sav")

    resolved = resolve_model_path(model_path)
    if resolved is None:
        st.error(f"Model tidak ditemukan: `{model_path}`. Pastikan file .sav ada di repository.")
        return
    model = load_model(model_path)
    if model is None or model["model"] is None:
        st.error("Model gagal dimuat, atau isi file .sav tidak berisi model yang dikenali.")
        return

    with st.sidebar:
        st.caption(f"Aktif: {os.path.basename(resolved)}")
        with st.expander("Detail model"):
            st.markdown("""
**Algoritma** — Random Forest
**Fitur** — GLCM: contrast, dissimilarity, homogeneity, energy, correlation, ASM (mean, std, range)
**Input** — grayscale 128×128
            """)

    # ---- Upload ----
    section_title("Unggah citra")
    uploaded_files = st.file_uploader("Format PNG, JPG, atau JPEG",
                                      type=["png", "jpg", "jpeg"], accept_multiple_files=True)

    if not uploaded_files:
        section_title("Kelas yang dapat dideteksi")
        cards = "".join(f"""
            <div class="metric" style="--c:{CLASS_COLORS[cls]}">
                <div class="card-title">{cls}</div>
                <div class="card-desc">{CLASS_DESC[cls]}</div>
            </div>""" for cls in CLASS_NAMES)
        st.markdown(f'<div class="grid-4">{cards}</div>', unsafe_allow_html=True)
        return

    section_title(f"Pratinjau · {len(uploaded_files)} citra")
    cols = st.columns(6)
    for idx, uf in enumerate(uploaded_files):
        with cols[idx % 6]:
            st.image(Image.open(uf), caption=uf.name, use_container_width=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    _, c, _ = st.columns([1, 1, 1])
    with c:
        predict_button = st.button("Jalankan analisis", type="primary", use_container_width=True)

    model_name = os.path.basename(resolved)
    run_key    = (model_name, tuple((uf.name, uf.size) for uf in uploaded_files))

    if predict_button:
        progress = st.progress(0, text="Memulai analisis...")
        results  = []
        for idx, uf in enumerate(uploaded_files):
            progress.progress(idx / len(uploaded_files), text=f"Menganalisis {uf.name}")
            image = Image.open(uf).copy()
            pc, conf, prob = predict_image(image, model)
            if pc is not None:
                results.append({"filename": uf.name, "image": image,
                                "predicted_class": pc, "confidence": conf, "probabilities": prob})
        progress.empty()
        st.session_state.analysis = {"key": run_key, "results": results,
                                     "model": model_name, "time": datetime.now()}

    analysis = st.session_state.get("analysis")
    if not analysis or analysis["key"] != run_key:
        return
    results = analysis["results"]

    if not results:
        st.error("Tidak ada citra yang berhasil diproses.")
        return

    # ---- Summary ----
    section_title("Ringkasan hasil")
    counts = {c: 0 for c in CLASS_NAMES}
    for r in results:
        counts[r["predicted_class"]] += 1
    cards = "".join(f"""
        <div class="metric" style="--c:{CLASS_COLORS[cls]}">
            <div class="label">{cls}</div>
            <div class="value">{counts[cls]}</div>
        </div>""" for cls in CLASS_NAMES)
    st.markdown(f'<div class="grid-4">{cards}</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="disclaimer" style="margin-top:1rem;">
        Hasil ini merupakan alat bantu skrining dan tidak menggantikan diagnosis oleh dokter spesialis.
    </div>
    """, unsafe_allow_html=True)

    # ---- Detail ----
    section_title("Detail per citra")
    for idx, r in enumerate(results):
        color = CLASS_COLORS[r["predicted_class"]]
        with st.container(border=True, key=f"card_result_{idx}"):
            ca, cb_ = st.columns([1, 2.2], gap="large")
            with ca:
                st.image(r["image"], use_container_width=True)
            with cb_:
                st.markdown(f"""
                <div style="font-size:0.78rem;color:#98A2B3;margin-bottom:0.35rem;">CITRA {idx + 1} DARI {len(results)}</div>
                <div class="kv">
                    <div class="k">File</div><div class="v">{html.escape(r['filename'])}</div>
                    <div class="k">Prediksi</div><div class="v"><span class="badge" style="--c:{color}">{r['predicted_class']}</span></div>
                    <div class="k">Confidence</div><div class="v">{r['confidence'] * 100:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)
                st.plotly_chart(create_probability_chart(r["probabilities"]),
                                use_container_width=True, config={"displayModeBar": False},
                                key=f"chart_{idx}")

    # ---- Download ----
    section_title("Ekspor")
    df_out = pd.DataFrame([{
        "Filename":            r["filename"],
        "Predicted Class":     r["predicted_class"],
        "Confidence (%)":      f"{r['confidence'] * 100:.2f}",
        "Glioma Prob (%)":     f"{r['probabilities']['Glioma Tumor'] * 100:.2f}",
        "Meningioma Prob (%)": f"{r['probabilities']['Meningioma Tumor'] * 100:.2f}",
        "No Tumor Prob (%)":   f"{r['probabilities']['No Tumor'] * 100:.2f}",
        "Pituitary Prob (%)":  f"{r['probabilities']['Pituitary Tumor'] * 100:.2f}",
    } for r in results])
    st.markdown(
        '<div class="table-wrap">' + df_out.to_html(index=False, classes="data-table", border=0, escape=True) + "</div>",
        unsafe_allow_html=True,
    )

    stamp = analysis["time"].strftime("%Y%m%d_%H%M%S")
    d1, d2, _ = st.columns([1.2, 1.2, 3])
    with d1:
        st.download_button(
            label="Unduh laporan Excel",
            data=build_excel_report(results, analysis["model"], analysis["time"]),
            file_name=f"NeuroScan_Laporan_{stamp}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary", use_container_width=True, key="dl_xlsx",
        )
    with d2:
        st.download_button(
            label="Unduh CSV",
            data=df_out.to_csv(index=False),
            file_name=f"NeuroScan_Laporan_{stamp}.csv",
            mime="text/csv", use_container_width=True, key="dl_csv",
        )


def developer_page():
    page_header("Tentang", "Profil Pengembang")

    _, col, _ = st.columns([1, 3, 1])
    with col:
        with st.container(border=True, key="card_dev"):
            base_dir   = os.path.dirname(os.path.abspath(__file__))
            photo_path = next((os.path.join(base_dir, f)
                               for f in ["profil.jpeg", "profil.jpg", "profil.png"]
                               if os.path.exists(os.path.join(base_dir, f))), None)

            if photo_path:
                cp, ci = st.columns([1, 3], gap="medium")
                with cp:
                    try:
                        st.image(Image.open(photo_path), use_container_width=True)
                    except Exception:
                        pass
                with ci:
                    st.markdown("""
                    <div style="padding-top:0.75rem;">
                        <div class="dev-name">Jihan Suci Ananda</div>
                        <div class="dev-role">AI/ML Engineer &amp; Data Scientist</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="dev-head">
                    <div class="dev-avatar">JS</div>
                    <div>
                        <div class="dev-name">Jihan Suci Ananda</div>
                        <div class="dev-role">AI/ML Engineer &amp; Data Scientist</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("""
            <div class="section-title" style="margin-top:0.5rem;">Informasi</div>
            <div class="kv">
                <div class="k">Nama lengkap</div><div class="v">Jihan Suci Ananda</div>
                <div class="k">Tempat, tgl lahir</div><div class="v">Sungai Penuh, 25 Januari 2002</div>
                <div class="k">Posisi</div><div class="v">AI/ML Engineer &amp; Data Scientist</div>
            </div>

            <div class="section-title">Tentang</div>
            <p style="font-size:0.92rem;line-height:1.7;color:#475467;margin:0;">
                AI/ML Engineer yang berfokus pada pengembangan solusi berbasis kecerdasan buatan untuk
                bidang kesehatan dan teknologi. Berpengalaman membangun sistem deteksi tumor otak dengan
                machine learning, dengan tujuan membantu tenaga medis melakukan diagnosis yang lebih akurat
                dan efisien. Keahlian meliputi computer vision, machine learning, dan pengembangan aplikasi web.
            </p>
            """, unsafe_allow_html=True)

            skills = ["Python", "Machine Learning", "Computer Vision", "Scikit-learn",
                      "Streamlit", "OpenCV", "Data Analysis", "GLCM"]
            st.markdown(
                '<div class="section-title">Keahlian</div>'
                + "".join(f'<span class="skill">{s}</span>' for s in skills),
                unsafe_allow_html=True,
            )

    st.markdown(f"""
    <div class="app-footer">NeuroScan AI v{APP_VERSION} · {datetime.now().year}</div>
    """, unsafe_allow_html=True)


# ==================== ROUTER ====================
def nav_button(label, active, key):
    return st.button(label, key=key, use_container_width=True,
                     type="primary" if active else "secondary")


def main():
    if not st.session_state.logged_in:
        login_page()
        return

    dev  = st.session_state.show_developer_page
    page = st.session_state.current_page

    with st.sidebar:
        st.markdown("""
        <div class="brand">
            <div class="brand-mark">NS</div>
            <div>
                <div class="brand-name">NeuroScan AI</div>
                <div class="brand-sub">Brain Tumor Classifier</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        name = st.session_state.username or "Guest"
        st.markdown(f"""
        <div class="user-chip">
            <div class="avatar">{html.escape(name[:1].upper())}</div>
            <div>
                <div class="name">{html.escape(name)}</div>
                <div class="role">Akses tamu</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="nav-label">Menu</div>', unsafe_allow_html=True)
        if nav_button("Beranda", page == "home" and not dev, "nav_home"):
            st.session_state.current_page, st.session_state.show_developer_page = "home", False
            st.rerun()
        if nav_button("Klasifikasi MRI", page == "predict" and not dev, "nav_predict"):
            st.session_state.current_page, st.session_state.show_developer_page = "predict", False
            st.rerun()
        if nav_button("Pengembang", dev, "nav_dev"):
            st.session_state.show_developer_page = True
            st.rerun()

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        st.divider()

    if dev:
        developer_page()
    elif page == "home":
        home_page()
    else:
        main_app()

    with st.sidebar:
        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        if st.button("Keluar", key="logout", use_container_width=True):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()
        st.caption(f"v{APP_VERSION} · {datetime.now().year}")


if __name__ == "__main__":
    main()
