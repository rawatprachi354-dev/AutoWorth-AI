"""
AutoWorth AI - Car Resale Price Predictor
Streamlit front-end for the pipeline saved by `Car Price Prediction.py`.

Run:
    pip install streamlit pandas numpy scikit-learn xgboost joblib altair
    streamlit run app.py

Keep `car_price_model.pkl` (and optionally model_comparison.csv + the PNG charts
produced by your training script) in the same folder as this file.
"""

from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "car_price_model.pkl"
CURRENT_YEAR = 2026  # must match CURRENT_YEAR in the training script
INR_PER_LAKH = 100_000

st.set_page_config(
    page_title="AutoWorth AI | Car Price Predictor",
        layout="wide",
    initial_sidebar_state="expanded",
)

# Approximate mean Present_Price (lakhs) per brand/model keyword from the
# "car data.csv" dataset. Upload the CSV in the sidebar to get exact values.
FALLBACK_GOODWILL = {
    "800": 2.3, "alto": 3.6, "omni": 2.6, "wagon": 5.5, "ritz": 5.6,
    "swift": 6.0, "dzire": 7.0, "ignis": 5.7, "baleno": 7.5, "sx4": 8.0,
    "ciaz": 9.8, "ertiga": 10.0, "vitara": 9.8, "s": 8.9,
    "i10": 4.5, "grand": 6.0, "i20": 7.5, "eon": 3.5, "xcent": 6.5,
    "verna": 10.5, "creta": 13.0, "elantra": 15.0, "santro": 4.5,
    "city": 11.0, "brio": 5.5, "amaze": 7.5, "jazz": 8.5, "civic": 12.0,
    "etios": 7.5, "corolla": 20.0, "innova": 25.0, "fortuner": 30.0, "camry": 25.0,
    "bajaj": 1.5, "royal": 1.9, "ktm": 2.4, "hero": 0.9, "honda": 0.9,
    "yamaha": 0.9, "tvs": 0.8, "activa": 0.6, "suzuki": 1.0, "jawa": 1.9,
    "hyosung": 3.0, "um": 1.5,
}

# ----------------------------------------------------------------------------
# STYLING
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Poppins', sans-serif; }

/* Animated dark gradient background */
.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(124, 58, 237, 0.28), transparent 38%),
        radial-gradient(circle at 88% 18%, rgba(6, 182, 212, 0.22), transparent 40%),
        radial-gradient(circle at 50% 100%, rgba(236, 72, 153, 0.16), transparent 45%),
        #0b1020;
    color: #e6e9f5;
}

#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1250px; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(14, 19, 40, 0.88);
    backdrop-filter: blur(14px);
    border-right: 1px solid rgba(255, 255, 255, 0.07);
}
section[data-testid="stSidebar"] * { color: #dfe3f7; }
.side-title {
    font-weight: 700; font-size: 1.05rem; letter-spacing: .4px;
    background: linear-gradient(90deg, #a78bfa, #22d3ee);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin: .2rem 0 .6rem 0;
}

/* Hero */
.hero {
    position: relative; overflow: hidden;
    padding: 2.6rem 2.4rem; border-radius: 26px;
    background: linear-gradient(135deg, rgba(124,58,237,.55), rgba(6,182,212,.35) 60%, rgba(236,72,153,.35));
    border: 1px solid rgba(255,255,255,.14);
    box-shadow: 0 25px 60px rgba(0,0,0,.45);
    margin-bottom: 1.6rem;
}
.hero::after {
    content: ""; position: absolute; right: -60px; top: -60px;
    width: 260px; height: 260px; border-radius: 50%;
    background: radial-gradient(circle, rgba(255,255,255,.22), transparent 70%);
}
.hero h1 {
    font-size: 2.8rem; font-weight: 800; margin: 0; line-height: 1.1; color: #fff;
}
.hero h1 span {
    background: linear-gradient(90deg, #fde68a, #fb7185);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { font-size: 1.05rem; color: #e8eafc; margin: .7rem 0 1.1rem 0; max-width: 640px; font-weight: 300; }
.pill {
    display: inline-block; padding: .3rem .85rem; margin: 0 .4rem .4rem 0;
    border-radius: 999px; font-size: .78rem; font-weight: 500;
    background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22); color: #fff;
}

/* Glass cards */
.glass {
    background: rgba(255,255,255,.055);
    border: 1px solid rgba(255,255,255,.10);
    border-radius: 20px; padding: 1.3rem 1.4rem;
    backdrop-filter: blur(12px);
    box-shadow: 0 10px 30px rgba(0,0,0,.28);
    transition: transform .25s ease, border-color .25s ease;
    height: 100%;
}
.glass:hover { transform: translateY(-4px); border-color: rgba(167,139,250,.55); }
.kpi-label { font-size: .75rem; text-transform: uppercase; letter-spacing: 1.2px; color: #9aa3c7; }
.kpi-value { font-size: 1.7rem; font-weight: 700; color: #fff; margin-top: .15rem; }
.kpi-sub { font-size: .8rem; color: #8ea0d6; }

/* Prediction card */
.result {
    text-align: center; padding: 2rem 1.4rem; border-radius: 24px;
    background: linear-gradient(145deg, rgba(16,185,129,.25), rgba(6,182,212,.18));
    border: 1px solid rgba(52,211,153,.45);
    box-shadow: 0 0 45px rgba(16,185,129,.25), inset 0 0 30px rgba(255,255,255,.04);
    animation: glow 3s ease-in-out infinite alternate;
}
@keyframes glow { from { box-shadow: 0 0 25px rgba(16,185,129,.2);} to { box-shadow: 0 0 55px rgba(34,211,238,.35);} }
.result .tag { font-size: .8rem; letter-spacing: 2px; text-transform: uppercase; color: #a7f3d0; }
.result .price {
    font-size: 3.9rem; font-weight: 800; line-height: 1.1; margin: .3rem 0;
    background: linear-gradient(90deg, #ffffff, #6ee7b7);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.result .rupees { font-size: 1.15rem; color: #d1fae5; font-weight: 500; }
.result .range { margin-top: .9rem; font-size: .88rem; color: #bbf7d0; }

/* Range bar */
.bar-wrap { margin-top: 1.1rem; }
.bar-track {
    position: relative; height: 10px; border-radius: 999px;
    background: rgba(255,255,255,.15);
}
.bar-fill {
    position: absolute; top: 0; height: 10px; border-radius: 999px;
    background: linear-gradient(90deg, #22d3ee, #34d399);
}
.bar-dot {
    position: absolute; top: -5px; width: 20px; height: 20px; border-radius: 50%;
    background: #fff; box-shadow: 0 0 12px #fff; transform: translateX(-50%);
}


/* Icons */
.ic { display: inline-flex; align-items: center; vertical-align: middle; margin-right: .5rem; }
.ic svg { display: block; }
.sec .ic { color: #22d3ee; }
.side-title .ic { color: #a78bfa; -webkit-text-fill-color: initial; }
.pill .ic { margin-right: .4rem; color: #fff; }
.pill .ic svg { width: 14px; height: 14px; }
.kpi-label .ic { color: #a78bfa; margin-right: .4rem; }
.glass h3 .ic { color: #22d3ee; }
.tip { display: flex; align-items: flex-start; gap: .8rem; margin-bottom: .6rem; padding: .85rem 1.1rem; }
.tip .ic { color: #22d3ee; margin: .1rem 0 0 0; }
.tip.warn .ic { color: #fbbf24; }
.tip.good .ic { color: #34d399; }

/* Section headers */
.sec { font-size: 1.25rem; font-weight: 700; margin: 1.5rem 0 .8rem 0; color: #fff; }
.sec small { font-weight: 400; color: #9aa3c7; font-size: .85rem; margin-left: .5rem; }

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 600; font-size: .95rem; padding: .6rem 1.2rem; border-radius: 12px 12px 0 0;
}
button[data-baseweb="tab"][aria-selected="true"] { color: #22d3ee !important; }
div[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, #8b5cf6, #22d3ee) !important; height: 3px; }

/* Buttons */
div.stButton > button {
    width: 100%; border: none; border-radius: 14px; padding: .8rem 1rem;
    font-weight: 700; font-size: 1rem; color: #fff;
    background: linear-gradient(90deg, #7c3aed, #06b6d4);
    box-shadow: 0 10px 25px rgba(124,58,237,.4);
    transition: transform .2s ease, box-shadow .2s ease;
}
div.stButton > button:hover {
    transform: translateY(-2px) scale(1.01);
    box-shadow: 0 14px 34px rgba(6,182,212,.5); color: #fff;
}

/* Misc widgets */
div[data-testid="stMetric"] {
    background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.09);
    padding: .9rem 1rem; border-radius: 16px;
}
div[data-testid="stMetricValue"] { color: #fff; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
.footer { text-align: center; color: #7f89b3; font-size: .8rem; margin-top: 3rem; }

/* Fix sidebar input visibility */
section[data-testid="stSidebar"] input {
    color: #ffffff !important;
    background-color: #1e2942 !important;
    -webkit-text-fill-color: #ffffff !important;
    caret-color: #22d3ee !important;
}

/* Number input and text input backgrounds */
section[data-testid="stSidebar"] div[data-baseweb="input"] {
    background-color: #1e2942 !important;
    border: 1px solid rgba(167, 139, 250, 0.4) !important;
    border-radius: 9px !important;
}

/* Selectbox selected value */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #1e2942 !important;
    border: 1px solid rgba(167, 139, 250, 0.4) !important;
    color: #ffffff !important;
}

section[data-testid="stSidebar"] div[data-baseweb="select"] * {
    color: #ffffff !important;
}

/* Dropdown options */
div[data-baseweb="popover"] ul {
    background-color: #1e2942 !important;
}

div[data-baseweb="popover"] li {
    color: #ffffff !important;
}

/* Slider text and selected value */
section[data-testid="stSidebar"] div[data-testid="stSlider"] * {
    color: #ffffff !important;
}

/* Slider labels */
section[data-testid="stSidebar"] div[data-testid="stSlider"] label {
    color: #dfe3f7 !important;
}

/* Number input +/- buttons */
section[data-testid="stSidebar"] button {
    color: #ffffff !important;
}

/* Placeholder text */
section[data-testid="stSidebar"] input::placeholder {
    color: #aab5d1 !important;
    -webkit-text-fill-color: #aab5d1 !important;
}

/* Fix Upload button visibility */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #7c3aed, #06b6d4) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button svg {
    fill: #ffffff !important;
    color: #ffffff !important;
}

/* Uploader instructions */
section[data-testid="stSidebar"] [data-testid="stFileUploader"] small,
section[data-testid="stSidebar"] [data-testid="stFileUploader"] p {
    color: #dfe3f7 !important;
}

/* File uploader outer box */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background-color: #1e2942 !important;
    border: 1px dashed rgba(167, 139, 250, 0.6) !important;
    border-radius: 10px !important;
}

/* File uploader instructions and size text */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* File type and size information */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #dfe3f7 !important;
    -webkit-text-fill-color: #dfe3f7 !important;
}

/* Make dropdown arrow icons visible */
section[data-testid="stSidebar"] [data-baseweb="select"] svg {
    color: #ffffff !important;
    fill: #ffffff !important;
    opacity: 1 !important;
    stroke: #ffffff !important;
}

/* Dropdown arrow container */
section[data-testid="stSidebar"] [data-baseweb="select"] [role="button"] {
    color: #ffffff !important;
}

/* Number input plus and minus icons */
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button svg {
    color: #ffffff !important;
    fill: #ffffff !important;
    stroke: #ffffff !important;
    opacity: 1 !important;
}

/* Number input buttons */
section[data-testid="stSidebar"] [data-testid="stNumberInput"] button {
    background-color: #263653 !important;
    color: #ffffff !important;
    border-left: 1px solid rgba(167, 139, 250, 0.35) !important;
}

/* Slider thumb and controls */
section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    border: 2px solid #ffffff !important;
}

</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def build_row(
    present_price,
    driven_kms,
    fuel,
    seller,
    trans,
    owner,
    age,
    goodwill,
    car_name
):
    """
    Build input using exactly the same features
    used by the corrected training script.

    goodwill is retained for compatibility with
    the existing interface but is not used by this model.
    """

    kms_per_year = driven_kms / max(age, 1)

    return pd.DataFrame([{
        "Car_Name": str(car_name).strip().lower(),
        "Present_Price": present_price,
        "Kms_Driven": driven_kms,
        "Fuel_Type": fuel,
        "Seller_Type": seller,
        "Transmission": trans,
        "Owner": owner,
        "Car_Age": age,
        "Kms_Per_Year": kms_per_year
    }])


def predict_lakhs(model, **kw) -> float:
    row = build_row(**kw)

    prediction_log = model.predict(row)[0]

    return float(np.expm1(prediction_log))


def fmt_inr(lakhs: float) -> str:
    return f"₹ {lakhs * INR_PER_LAKH:,.0f}"



# ----------------------------------------------------------------------------
# ICONS  (inline outline SVGs, Lucide/Feather style - no emoji, no extra deps)
# ----------------------------------------------------------------------------
ICON_PATHS = {
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "trending-down": '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "sliders": '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/><line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/><line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/><line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/><line x1="18" x2="22" y1="16" y2="16"/>',
    "lightbulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "fuel": '<line x1="3" x2="15" y1="22" y2="22"/><line x1="4" x2="14" y1="9" y2="9"/><path d="M14 22V4a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v18"/><path d="M14 13h2a2 2 0 0 1 2 2v2a2 2 0 0 0 2 2 2 2 0 0 0 2-2V9.83a2 2 0 0 0-.59-1.42L18 5"/>',
    "route": '<circle cx="6" cy="19" r="3"/><path d="M9 19h8.5a3.5 3.5 0 0 0 0-7h-11a3.5 3.5 0 0 1 0-7H15"/><circle cx="18" cy="5" r="3"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
    "trophy": '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>',
    "image": '<rect width="18" height="18" x="3" y="3" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.09-3.09a2 2 0 0 0-2.82 0L6 21"/>',
    "percent": '<line x1="19" x2="5" y1="5" y2="19"/><circle cx="6.5" cy="6.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/>',
    "calendar": '<rect width="18" height="18" x="3" y="4" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "wallet": '<path d="M19 7V4a1 1 0 0 0-1-1H5a2 2 0 0 0 0 4h15a1 1 0 0 1 1 1v4h-3a2 2 0 0 0 0 4h3a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1"/><path d="M3 5v14a2 2 0 0 0 2 2h15a1 1 0 0 0 1-1v-4"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "code": '<polyline points="16 18 22 12 16 6"/><polyline points="8 6 2 12 8 18"/>',
    "workflow": '<rect width="8" height="8" x="3" y="3" rx="2"/><path d="M7 11v4a2 2 0 0 0 2 2h4"/><rect width="8" height="8" x="13" y="13" rx="2"/>',
    "leaf": '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>',
    "user": '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "gauge": '<path d="m12 14 4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/>',
}


def icon(name: str, size: int = 18) -> str:
    """Return an inline SVG icon wrapped in a span (inherits text colour via CSS)."""
    return (
        f'<span class="ic"><svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{ICON_PATHS[name]}</svg></span>'
    )


# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero">
        <h1>Auto<span>Worth</span> AI</h1>
        <p>Find out what your used car is really worth in seconds. Powered by a
        machine-learning pipeline trained, cross-validated and tuned on real
        resale data.</p>
        <span class="pill">{icon("zap")}Instant Prediction</span>
        <span class="pill">{icon("cpu")}Gradient-Boosted Models</span>
        <span class="pill">{icon("trending-down")}Depreciation Forecast</span>
        <span class="pill">{icon("search")}Explainable Insights</span>
    </div>
    """,
    unsafe_allow_html=True,
)

model = load_model()
if model is None:
    st.error(
        "**car_price_model.pkl not found.** Run your training script first, then "
        "place the generated `car_price_model.pkl` in the same folder as `app.py`."
    )
    st.stop()

# ----------------------------------------------------------------------------
# SIDEBAR - INPUTS
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f'<div class="side-title">{icon("sliders")}Configure Your Car</div>', unsafe_allow_html=True)

    csv_file = st.file_uploader(
        "Optional: upload car data.csv for exact brand values", type=["csv"]
    )
    goodwill_map = dict(FALLBACK_GOODWILL)
    if csv_file is not None:
        try:
            goodwill_map = goodwill_from_csv(csv_file.getvalue())
            st.success(f"Loaded {len(goodwill_map)} brands from your dataset")
        except Exception as e:  # noqa: BLE001
            st.warning(f"Could not read CSV, using built-in estimates. ({e})")

    brands = sorted(goodwill_map) + ["custom"]
    brand = st.selectbox("Brand / Model keyword", brands, index=brands.index("swift") if "swift" in brands else 0)
    if brand == "custom":
        goodwill = st.number_input("Brand average showroom price (lakhs)", 0.3, 100.0, 7.0, 0.1)
    else:
        goodwill = float(goodwill_map[brand])
        st.caption(f"Brand average showroom price: **{goodwill:.2f} lakhs**")

    present_price = st.number_input("Current showroom price (lakhs)", 0.3, 100.0, 9.85, 0.1)
    purchase_year = st.slider("Year of purchase", 2003, CURRENT_YEAR, 2017)
    driven_kms = st.number_input("Kilometres driven", 0, 500_000, 28_000, 1_000)

    c1, c2 = st.columns(2)
    fuel = c1.selectbox("Fuel", ["Petrol", "Diesel", "CNG"])
    trans = c2.selectbox("Gearbox", ["Manual", "Automatic"])
    seller = c1.selectbox("Seller", ["Dealer", "Individual"])
    owner = c2.selectbox("Previous owners", [0, 1, 3], help="0 = first owner")

    st.markdown("---")
    go = st.button("Predict Price", icon=":material/bolt:")


age = CURRENT_YEAR - purchase_year

inputs = dict(
    present_price=present_price,
    driven_kms=driven_kms,
    fuel=fuel,
    seller=seller,
    trans=trans,
    owner=owner,
    age=age,
    goodwill=goodwill,
    car_name=brand
)


# ----------------------------------------------------------------------------
# TABS
# ----------------------------------------------------------------------------
tab_predict, tab_insights, tab_perf, tab_about = st.tabs(
    [":material/payments: Prediction", ":material/insights: What-If Insights", ":material/leaderboard: Model Performance", ":material/info: About"]
)

# ============================ TAB 1 : PREDICTION ============================
with tab_predict:
    price = predict_lakhs(model, **inputs)
    low, high = price * 0.88, price * 1.12  # indicative +/-12% band
    retained = price / present_price * 100
    kpy = driven_kms / max(age, 1)

    left, right = st.columns([1.15, 1], gap="large")

    with left:
        st.markdown(
            f"""
            <div class="result">
                <div class="tag">Estimated resale value</div>
                <div class="price">{price:.2f} Lakhs</div>
                <div class="rupees">{fmt_inr(price)}</div>
                <div class="range">Likely range: <b>{low:.2f}</b> – <b>{high:.2f}</b> lakhs</div>
                <div class="bar-wrap">
                    <div class="bar-track">
                        <div class="bar-fill" style="left:15%; width:70%;"></div>
                        <div class="bar-dot" style="left:50%;"></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        k1, k2 = st.columns(2)
        k1.markdown(
            f'<div class="glass"><div class="kpi-label">{icon("percent", 14)}Value retained</div>'
            f'<div class="kpi-value">{retained:.0f}%</div>'
            f'<div class="kpi-sub">of showroom price</div></div>',
            unsafe_allow_html=True,
        )
        k2.markdown(
            f'<div class="glass"><div class="kpi-label">{icon("calendar", 14)}Car age</div>'
            f'<div class="kpi-value">{age} yrs</div>'
            f'<div class="kpi-sub">bought in {purchase_year}</div></div>',
            unsafe_allow_html=True,
        )
        st.write("")
        k3, k4 = st.columns(2)
        k3.markdown(
            f'<div class="glass"><div class="kpi-label">{icon("activity", 14)}Usage intensity</div>'
            f'<div class="kpi-value">{kpy:,.0f}</div>'
            f'<div class="kpi-sub">km per year</div></div>',
            unsafe_allow_html=True,
        )
        k4.markdown(
            f'<div class="glass"><div class="kpi-label">{icon("wallet", 14)}Value lost</div>'
            f'<div class="kpi-value">{present_price - price:.2f} L</div>'
            f'<div class="kpi-sub">vs. showroom price</div></div>',
            unsafe_allow_html=True,
        )

    # Smart tips
    st.markdown(f'<div class="sec">{icon("lightbulb")}Smart Tips<small>based on your inputs</small></div>', unsafe_allow_html=True)
    tips = []
    if kpy > 15000:
        tips.append(("gauge", "warn", "High annual mileage is pulling the value down. Highlight your service history to buyers."))
    elif kpy < 6000 and age > 2:
        tips.append(("leaf", "good", "Low usage for its age is a strong selling point. Mention it in the listing."))
    if owner > 0:
        tips.append(("user", "", "Multiple previous owners usually reduce resale value. A clean paper trail helps."))
    if seller == "Individual":
        tips.append(("users", "", "Selling privately typically fetches more than a dealer, but takes longer."))
    if fuel == "Diesel" and age > 8:
        tips.append(("fuel", "warn", "Older diesel cars face regulatory risk in some cities, so price competitively."))
    if present_price > 20 or driven_kms > 100_000:
        tips.append(("alert", "warn", "Your inputs are near the edge of the training data (outliers were removed), so treat this as a rough estimate."))
    if not tips:
        tips.append(("check", "good", "Your car profile looks typical. The estimate should be reliable."))
    for ic, cls, t in tips:
        st.markdown(f'<div class="glass tip {cls}">{icon(ic, 20)}<div>{t}</div></div>', unsafe_allow_html=True)

# ============================ TAB 2 : INSIGHTS ==============================
with tab_insights:
    st.markdown(f'<div class="sec">{icon("trending-down")}Depreciation Forecast<small>how value drops as your car ages</small></div>', unsafe_allow_html=True)

    kms_per_year_now = driven_kms / max(age, 1)
    years = list(range(0, 16))
    forecast = []
    for a in years:
        p = predict_lakhs(model, **{**inputs, "age": a, "driven_kms": kms_per_year_now * max(a, 0)})
        forecast.append({"Car Age (years)": a, "Predicted Price (lakhs)": round(p, 2)})
    f_df = pd.DataFrame(forecast)

    area = (
        alt.Chart(f_df)
        .mark_area(
            line={"color": "#22d3ee", "strokeWidth": 3},
            color=alt.Gradient(
                gradient="linear",
                stops=[alt.GradientStop(color="rgba(34,211,238,0.55)", offset=0),
                       alt.GradientStop(color="rgba(124,58,237,0.05)", offset=1)],
                x1=1, x2=1, y1=1, y2=0,
            ),
            interpolate="monotone",
        )
        .encode(x="Car Age (years):Q", y="Predicted Price (lakhs):Q",
                tooltip=["Car Age (years)", "Predicted Price (lakhs)"])
    )
    pts = alt.Chart(f_df).mark_circle(size=70, color="#fde68a").encode(
        x="Car Age (years):Q", y="Predicted Price (lakhs):Q")
    now_rule = alt.Chart(pd.DataFrame({"x": [age]})).mark_rule(
        color="#fb7185", strokeDash=[6, 4], size=2).encode(x="x:Q")
    st.altair_chart((area + pts + now_rule).properties(height=340).configure(background="transparent")
                    .configure_axis(labelColor="#c7cdee", titleColor="#c7cdee", gridColor="rgba(255,255,255,.08)")
                    .configure_view(strokeWidth=0), use_container_width=True)
    st.caption("The red dashed line marks your car's current age.")

    c_left, c_right = st.columns(2, gap="large")

    with c_left:
        st.markdown(f'<div class="sec">{icon("fuel")}Fuel Type Comparison</div>', unsafe_allow_html=True)
        fuel_df = pd.DataFrame({
            "Fuel": ["Petrol", "Diesel", "CNG"],
            "Price": [predict_lakhs(model, **{**inputs, "fuel": f}) for f in ["Petrol", "Diesel", "CNG"]],
        })
        bars = alt.Chart(fuel_df).mark_bar(cornerRadiusTopLeft=10, cornerRadiusTopRight=10, size=60).encode(
            x=alt.X("Fuel:N", sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Price:Q", title="Price (lakhs)"),
            color=alt.Color("Fuel:N", legend=None,
                            scale=alt.Scale(range=["#8b5cf6", "#22d3ee", "#f472b6"])),
            tooltip=["Fuel", alt.Tooltip("Price:Q", format=".2f")],
        ).properties(height=300).configure(background="transparent").configure_axis(
            labelColor="#c7cdee", titleColor="#c7cdee", gridColor="rgba(255,255,255,.08)"
        ).configure_view(strokeWidth=0)
        st.altair_chart(bars, use_container_width=True)

    with c_right:
        st.markdown(f'<div class="sec">{icon("route")}Mileage Impact</div>', unsafe_allow_html=True)
        km_grid = np.linspace(5_000, 200_000, 25)
        km_df = pd.DataFrame({
            "Kilometres": km_grid,
            "Price (lakhs)": [predict_lakhs(model, **{**inputs, "driven_kms": float(k)}) for k in km_grid],
        })
        line = alt.Chart(km_df).mark_line(color="#f472b6", strokeWidth=3, interpolate="monotone").encode(
            x=alt.X("Kilometres:Q", axis=alt.Axis(format="~s")),
            y=alt.Y("Price (lakhs):Q"),
            tooltip=[alt.Tooltip("Kilometres:Q", format=",.0f"), alt.Tooltip("Price (lakhs):Q", format=".2f")],
        ).properties(height=300).configure(background="transparent").configure_axis(
            labelColor="#c7cdee", titleColor="#c7cdee", gridColor="rgba(255,255,255,.08)"
        ).configure_view(strokeWidth=0)
        st.altair_chart(line, use_container_width=True)

    st.markdown(f'<div class="sec">{icon("layers")}Gearbox &amp; Seller Scenarios</div>', unsafe_allow_html=True)
    combos = []
    for t in ["Manual", "Automatic"]:
        for s in ["Dealer", "Individual"]:
            combos.append({"Gearbox": t, "Seller": s,
                           "Predicted (lakhs)": round(predict_lakhs(model, **{**inputs, "trans": t, "seller": s}), 2)})
    st.dataframe(pd.DataFrame(combos), use_container_width=True, hide_index=True)

# ============================ TAB 3 : PERFORMANCE ===========================
with tab_perf:
    comp_path = BASE_DIR / "model_comparison.csv"
    if comp_path.exists():
        comp = pd.read_csv(comp_path)
        best = comp.sort_values("R2", ascending=False).iloc[0]
        st.markdown(f'<div class="sec">{icon("trophy")}Leaderboard<small>evaluated on the held-out test set</small></div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best model", best["Model"])
        m2.metric("R² score", f"{best['R2']:.3f}")
        m3.metric("RMSE", f"{best['RMSE']:.2f} L")
        m4.metric("MAE", f"{best['MAE']:.2f} L")

        chart = alt.Chart(comp).mark_bar(cornerRadiusEnd=8, height=26).encode(
            y=alt.Y("Model:N", sort="-x", title=None),
            x=alt.X("R2:Q", title="R² score", scale=alt.Scale(domain=[min(0, comp["R2"].min()), 1])),
            color=alt.Color("R2:Q", legend=None, scale=alt.Scale(range=["#7c3aed", "#22d3ee"])),
            tooltip=["Model", alt.Tooltip("R2:Q", format=".4f"),
                     alt.Tooltip("RMSE:Q", format=".3f"), alt.Tooltip("MAE:Q", format=".3f")],
        ).properties(height=300).configure(background="transparent").configure_axis(
            labelColor="#c7cdee", titleColor="#c7cdee", gridColor="rgba(255,255,255,.08)"
        ).configure_view(strokeWidth=0)
        st.altair_chart(chart, use_container_width=True)
        st.dataframe(comp.round(4), use_container_width=True, hide_index=True)
    else:
        st.info("`model_comparison.csv` not found. Run the training script to see the leaderboard here.")

    st.markdown(f'<div class="sec">{icon("image")}Diagnostic Charts<small>generated by your training script</small></div>', unsafe_allow_html=True)
    charts = [
        ("feature_importance.png", "Feature Importance"),
        ("actual_vs_predicted.png", "Actual vs Predicted"),
        ("residual_analysis.png", "Residual Analysis"),
        ("learning_curve.png", "Learning Curve"),
        ("correlation_heatmap.png", "Correlation Heatmap"),
        ("price_distribution.png", "Price Distribution"),
    ]
    available = [(BASE_DIR / f, cap) for f, cap in charts if (BASE_DIR / f).exists()]
    if available:
        cols = st.columns(2, gap="large")
        for i, (p, cap) in enumerate(available):
            with cols[i % 2]:
                st.image(str(p), caption=cap, use_container_width=True)
    else:
        st.caption("No chart images found next to app.py yet.")

# ============================ TAB 4 : ABOUT =================================
with tab_about:
    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown(
            f"""
            <div class="glass">
            <h3 style="margin-top:0;">{icon("workflow", 20)}How it works</h3>
            <ol style="line-height:1.9; color:#d5daf3;">
              <li><b>Clean</b> – duplicate and missing records handled</li>
              <li><b>Engineer</b> – car age and kilometres per year</li>
              <li><b>Transform</b> – log transformation of selling price</li>
              <li><b>Preprocess</b> – scaling and one-hot encoding</li>
              <li><b>Compare</b> – 6 models with 5-fold cross-validation</li>
              <li><b>Tune</b> – GridSearchCV on the winning model</li>
              <li><b>Evaluate</b> – R², RMSE and MAE</li>
            </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            f"""
            <div class="glass">
            <h3 style="margin-top:0;">{icon("code", 20)}Tech stack</h3>
            <span class="pill">Python</span><span class="pill">Pandas</span>
            <span class="pill">NumPy</span><span class="pill">Scikit-learn</span>
            <span class="pill">XGBoost</span><span class="pill">Joblib</span>
            <span class="pill">Streamlit</span><span class="pill">Altair</span>
            <h3>{icon("alert", 20)}Good to know</h3>
            <p style="color:#d5daf3; line-height:1.7;">
            Predictions are estimates from a historical dataset, not a formal valuation.
            Brand values use built-in approximations unless you upload the original CSV
            in the sidebar. Extremely expensive or very high-mileage cars fall outside
            the range the model learned from.
            </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown('<div class="footer">Built with Streamlit · AutoWorth AI</div>', unsafe_allow_html=True)
