import streamlit as st
import joblib
import numpy as np
import pandas as pd
import os

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="PMS Predictor",
    page_icon="🌸",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #fdf6f0;
    color: #3a2a2a;
}
h1, h2, h3 { font-family: 'Playfair Display', serif; }

.hero {
    background: linear-gradient(135deg, #e8b4c8 0%, #c9a0bb 50%, #a67a9e 100%);
    border-radius: 18px;
    padding: 2.2rem 2rem 1.8rem;
    margin-bottom: 2rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(166,122,158,0.18);
}
.hero h1 { color: #fff; font-size: 2.4rem; margin: 0 0 0.3rem; letter-spacing: -0.5px; }
.hero p  { color: rgba(255,255,255,0.88); font-size: 1rem; margin: 0; font-weight: 300; }

.card {
    background: #fff;
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.2rem;
    border: 1px solid #f0dde8;
    box-shadow: 0 2px 12px rgba(200,160,187,0.10);
}
.card h3 {
    color: #a67a9e;
    font-size: 1.1rem;
    margin-bottom: 1rem;
    border-bottom: 2px solid #f0dde8;
    padding-bottom: 0.5rem;
}

.scale-legend {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: #a67a9e;
    margin-top: -0.4rem;
    margin-bottom: 1.1rem;
    padding: 0 2px;
}

.result-box {
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
}
.result-pms    { background: linear-gradient(135deg, #f8d7e3, #e8b4c8); border: 2px solid #d4789a; }
.result-no-pms { background: linear-gradient(135deg, #d4f1e4, #a8dfc7); border: 2px solid #5fb893; }
.result-title  { font-family: 'Playfair Display', serif; font-size: 1.9rem; font-weight: 700; margin-bottom: 0.4rem; }
.result-subtitle { font-size: 0.95rem; opacity: 0.78; }

div.stButton > button {
    background: linear-gradient(135deg, #c9a0bb, #a67a9e) !important;
    color: white !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 0.7rem 2.5rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1.05rem !important;
    font-weight: 500 !important;
    box-shadow: 0 4px 18px rgba(166,122,158,0.35) !important;
    width: 100% !important;
}
div.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 24px rgba(166,122,158,0.45) !important;
}

.prob-bar-outer {
    background: #f0dde8;
    border-radius: 50px;
    height: 14px;
    width: 100%;
    margin: 0.7rem 0 0.3rem;
    overflow: hidden;
}
.prob-bar-inner {
    height: 100%;
    border-radius: 50px;
    background: linear-gradient(90deg, #c9a0bb, #a67a9e);
}
.prob-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    color: #7a5a6a;
}

.model-status {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.7rem 1rem;
    border-radius: 10px;
    font-size: 0.9rem;
}
.model-ok  { background: #e8f8f0; color: #2d7a56; border: 1px solid #a8dfc7; }
.model-err { background: #fde8ee; color: #a8304a; border: 1px solid #f0a0b8; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HERO
# ─────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🌸 PMS Predictor</h1>
    <p>AI-powered premenstrual syndrome assessment · Rate your symptoms & get a prediction</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  LOAD MODEL (hardcoded — place file next to app)
# ─────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "logreg_pms_model.pkl")


@st.cache_resource
def load_model(path):
    return joblib.load(path)

model = None
st.markdown('<div class="card"><h3>🤖 Model Status</h3>', unsafe_allow_html=True)
if os.path.exists(MODEL_PATH):
    try:
        model = load_model(MODEL_PATH)
        st.markdown(f"""
        <div class="model-status model-ok">
            ✅ &nbsp;<b>models/logreg_pms_model.pkl</b> loaded &nbsp;·&nbsp; <code>{type(model).__name__}</code>
        </div>""", unsafe_allow_html=True)
    except Exception as e:
        st.markdown(f"""
        <div class="model-status model-err">
            ❌ &nbsp;Failed to load model: {e}
        </div>""", unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="model-status model-err">
        ❌ &nbsp;<b>models/logreg_pms_model.pkl</b> not found — make sure the models/ folder exists next to this app.
    </div>""", unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
SCALE_LABELS = {0: "None", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Very Severe"}
SCALE_COLORS = {0: "#aaaaaa", 1: "#7bc98a", 2: "#f0c040", 3: "#f08040", 4: "#d94040"}

SCALE_LEGEND = """
<div class="scale-legend">
    <span>0 · None</span>
    <span>1 · Mild</span>
    <span>2 · Moderate</span>
    <span>3 · Severe</span>
    <span>4 · Very Severe</span>
</div>
"""

def symptom_slider(col, key, label):
    val = col.slider(label, min_value=0, max_value=4, value=0, key=key)
    color = SCALE_COLORS[val]
    col.markdown(
        f'<p style="font-size:0.75rem;color:{color};margin-top:-0.5rem;margin-bottom:0.8rem;">'
        f'● {SCALE_LABELS[val]}</p>',
        unsafe_allow_html=True
    )
    return val

# ─────────────────────────────────────────────
#  PSYCHOLOGICAL SYMPTOMS
# ─────────────────────────────────────────────
PSYCH = {
    'symptom_[mood_swings]':  '😤 Mood Swings',
    'symptom_[anxiety]':      '😰 Anxiety',
    'symptom_[depression]':   '😔 Depression',
    'symptom_[stress]':       '🤯 Stress',
}

st.markdown('<div class="card"><h3>🧠 Psychological Symptoms</h3>', unsafe_allow_html=True)
st.markdown(SCALE_LEGEND, unsafe_allow_html=True)
symptom_values = {}
col1, col2 = st.columns(2)
for i, (key, label) in enumerate(PSYCH.items()):
    col = col1 if i % 2 == 0 else col2
    symptom_values[key] = symptom_slider(col, key, label)
st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  PHYSICAL SYMPTOMS
# ─────────────────────────────────────────────
PHYS = {
    'symptom_[abdominal_cramps]':             '🤕 Abdominal Cramps',
    'symptom_[bloating]':                     '🫃 Bloating',
    'symptom_[headaches]':                    '🤦 Headaches',
    'symptom_[fatigue_or_tiredness]':         '😴 Fatigue / Tiredness',
    'symptom_[back_pain]':                    '🦴 Back Pain',
    'symptom_[muscle_pain]':                  '💪 Muscle Pain',
    'symptom_[sleep_disturbance]':            '🌙 Sleep Disturbance',
    'symptom_[nausea_or_vomitting]':          '🤢 Nausea / Vomiting',
    'symptom_[constipation]':                 '🚫 Constipation',
    'symptom_[diarrhea]':                     '🚽 Diarrhea',
    'symptom_[cravings_(sweet/salty_foods)]': '🍫 Cravings (Sweet/Salty)',
}

st.markdown('<div class="card"><h3>🩹 Physical Symptoms</h3>', unsafe_allow_html=True)
st.markdown(SCALE_LEGEND, unsafe_allow_html=True)
col1, col2 = st.columns(2)
for i, (key, label) in enumerate(PHYS.items()):
    col = col1 if i % 2 == 0 else col2
    symptom_values[key] = symptom_slider(col, key, label)
st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  CYCLE TIMING
# ─────────────────────────────────────────────
st.markdown('<div class="card"><h3>📅 Cycle Timing</h3>', unsafe_allow_html=True)
col_a, col_b = st.columns(2)
with col_a:
    symptoms_last = st.slider("Days symptoms have lasted", 0, 14, 2)
    st.markdown(
        f'<p style="font-size:0.75rem;color:#a67a9e;margin-top:-0.5rem;">'
        f'● {symptoms_last} day{"s" if symptoms_last != 1 else ""}</p>',
        unsafe_allow_html=True
    )
with col_b:
    before_symptoms = st.slider("Days before period symptoms started", 0, 14, 5)
    st.markdown(
        f'<p style="font-size:0.75rem;color:#a67a9e;margin-top:-0.5rem;">'
        f'● {before_symptoms} day{"s" if before_symptoms != 1 else ""}</p>',
        unsafe_allow_html=True
    )
st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  PREDICT BUTTON
# ─────────────────────────────────────────────
predict_btn = st.button("🔮 Predict PMS")

if predict_btn:
    if model is None:
        st.warning("⚠️ Model not loaded. Place **logreg_pms_model.pkl** in the same folder as the app and restart.")
    else:
        # Assemble features in exact training order
        ALL_SYMPTOM_KEYS = list(PSYCH.keys()) + list(PHYS.keys())
        input_data = {sym: [symptom_values[sym]] for sym in ALL_SYMPTOM_KEYS}
        input_data['symptoms_last']   = [symptoms_last]
        input_data['before_symptoms'] = [before_symptoms]
        X = pd.DataFrame(input_data)

        try:
            prediction = model.predict(X)[0]
            is_pms     = int(prediction) == 1

            prob_pms = None
            if hasattr(model, "predict_proba"):
                proba    = model.predict_proba(X)[0]
                classes  = list(model.classes_)
                prob_pms = proba[classes.index(1)] if 1 in classes else proba[-1]

            # ── Result card ──
            if is_pms:
                st.markdown("""
                <div class="result-box result-pms">
                    <div class="result-title">🌸 PMS Detected</div>
                    <div class="result-subtitle">
                        The model predicts premenstrual syndrome based on your symptom profile.
                    </div>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="result-box result-no-pms">
                    <div class="result-title">✅ No PMS Detected</div>
                    <div class="result-subtitle">
                        The model does not predict PMS based on your current symptom profile.
                    </div>
                </div>""", unsafe_allow_html=True)

            # ── Probability bar ──
            if prob_pms is not None:
                pct = round(prob_pms * 100, 1)
                st.markdown(f"""
                <div style="margin-top:1.2rem;">
                    <div class="prob-label">
                        <span>PMS Probability</span><span><b>{pct}%</b></span>
                    </div>
                    <div class="prob-bar-outer">
                        <div class="prob-bar-inner" style="width:{pct}%;"></div>
                    </div>
                </div>""", unsafe_allow_html=True)

            # ── Input summary ──
            with st.expander("📋 View input sent to model"):
                display_df = X.T.rename(columns={0: "Value"})
                display_df["Severity / Unit"] = display_df["Value"].apply(
                    lambda v: SCALE_LABELS.get(int(v), f"{int(v)} days") if int(v) <= 4 else f"{int(v)} days"
                )
                st.dataframe(display_df, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.info("Ensure the model was trained with the same feature names and column order shown above.")

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<hr style="border:none;border-top:1px solid #f0dde8;margin:2.5rem 0 1rem;">
<p style="text-align:center;font-size:0.78rem;color:#b09aa8;">
    This tool is for informational purposes only and is not a medical diagnosis.
    Always consult a qualified healthcare professional.
</p>
""", unsafe_allow_html=True)
