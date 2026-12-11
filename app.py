import json
import joblib
import pandas as pd
import streamlit as st
import tensorflow as tf

# Import custom transformers so joblib unpickles cleanly
from deep_learning.data_cleaning import MissingValueHandler, IQROutlierCapper  # noqa: F401
from deep_learning.features import ClinicalFeatureEngineer  # noqa: F401
from deep_learning.paths import MODEL_DIR


st.set_page_config(
    page_title="10-Year CVD Risk Predictor (MLP)",
    page_icon="🫀",
    layout="wide",
)


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_DIR / "improved_cvd_mlp.keras")
    preprocessor = joblib.load(MODEL_DIR / "bonus_preprocessor.joblib")
    with open(MODEL_DIR / "metadata.json", "r") as f:
        meta = json.load(f)
    return model, preprocessor, meta


st.title("🫀 Cardiovascular Disease (10-Year CHD) Risk Predictor")
st.markdown(
    "Based on **Auvee et al. (2026)** MLP approach, adapted and improved on the "
    "**Framingham Heart Study Dataset** using TensorFlow/Keras."
)

try:
    model, preprocessor, meta = load_artifacts()
    threshold = meta["threshold"]
except Exception:
    st.error("Model artifacts not found! Please run notebooks/04_model_comparison.ipynb first.")
    st.stop()

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Demographics & Lifestyle")
    male = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
    age = st.slider("Age (years)", 25, 85, 52)
    education = st.selectbox(
        "Education Level",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "1 - Some High School",
            2: "2 - High School / GED",
            3: "3 - Some College",
            4: "4 - College Degree",
        }[x],
    )
    current_smoker = st.selectbox("Current Smoker?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    cigs_per_day = st.number_input("Cigarettes per Day", min_value=0, max_value=70, value=0 if current_smoker == 0 else 15)

with col2:
    st.subheader("Medical History")
    bp_meds = st.selectbox("On Blood Pressure Medication?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    prevalent_stroke = st.selectbox("History of Stroke?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    prevalent_hyp = st.selectbox("Hypertensive?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    diabetes = st.selectbox("Diabetes?", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

with col3:
    st.subheader("Clinical Measurements")
    sys_bp = st.number_input("Systolic BP (mmHg)", min_value=80.0, max_value=260.0, value=130.0)
    dia_bp = st.number_input("Diastolic BP (mmHg)", min_value=45.0, max_value=150.0, value=82.0)
    tot_chol = st.number_input("Total Cholesterol (mg/dL)", min_value=100.0, max_value=500.0, value=230.0)
    bmi = st.number_input("BMI (kg/m²)", min_value=14.0, max_value=55.0, value=26.0)
    heart_rate = st.number_input("Heart Rate (bpm)", min_value=40.0, max_value=160.0, value=75.0)
    glucose = st.number_input("Glucose Level (mg/dL)", min_value=40.0, max_value=400.0, value=85.0)

st.divider()

if st.button("Predict 10-Year CHD Risk", type="primary", use_container_width=True):
    input_df = pd.DataFrame([{
        "male": male,
        "age": age,
        "education": education,
        "currentSmoker": current_smoker,
        "cigsPerDay": cigs_per_day,
        "BPMeds": bp_meds,
        "prevalentStroke": prevalent_stroke,
        "prevalentHyp": prevalent_hyp,
        "diabetes": diabetes,
        "totChol": tot_chol,
        "sysBP": sys_bp,
        "diaBP": dia_bp,
        "BMI": bmi,
        "heartRate": heart_rate,
        "glucose": glucose,
    }])

    X_processed = preprocessor.transform(input_df)
    risk_prob = float(model.predict(X_processed, verbose=0).ravel()[0])
    is_high_risk = risk_prob >= threshold

    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric(label="Predicted Risk Score", value=f"{risk_prob * 100:.1f}%")
        st.caption(f"Validation-tuned decision threshold: {threshold:.2f}")

    with res_col2:
        if is_high_risk:
            st.error("⚠️ **Elevated 10-Year CHD Risk Detected (Class 1)**")
            st.write("The model flagged elevated cardiovascular risk markers. Clinical follow-up is recommended.")
        else:
            st.success("✅ **Lower 10-Year CHD Risk (Class 0)**")
            st.write("The patient's indicators fall below the elevated-risk decision threshold.")
        st.progress(min(max(risk_prob, 0.0), 1.0))

    flags = []
    if sys_bp >= 140 or dia_bp >= 90:
        flags.append(f"Elevated Blood Pressure ({sys_bp:.0f}/{dia_bp:.0f} mmHg)")
    if (sys_bp - dia_bp) >= 60:
        flags.append(f"Wide Pulse Pressure ({sys_bp - dia_bp:.0f} mmHg)")
    if tot_chol >= 240:
        flags.append(f"High Total Cholesterol ({tot_chol:.0f} mg/dL)")
    if glucose >= 126 or diabetes == 1:
        flags.append("Elevated Glucose / Diabetes")
    if current_smoker == 1 and cigs_per_day > 0:
        flags.append(f"Active Smoking ({cigs_per_day} cigs/day)")

    if flags:
        st.warning("**Active Risk Factors Observed:** " + " • ".join(flags))

    st.caption("Disclaimer: Educational deep learning project prototype — not a medical diagnostic tool.")