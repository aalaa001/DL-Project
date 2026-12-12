import streamlit as st

from pipeline import (
    baseline_units,
    get_threshold,
    predict_decision,
    predict_probability,
    preprocessing,
)


PAPER_TEST_ROC_AUC = 0.7058
BASELINE_TEST_ROC_AUC = 0.6782


st.set_page_config(page_title="Heart disease score", layout="centered")
st.title("Heart disease score")
st.write("This tool reports a model score from Framingham study inputs.")

medians = dict(zip(preprocessing["feature_columns"], preprocessing["imputer"].statistics_))

with st.form("patient_values"):
    selected_model = st.radio(
        "Model",
        ["Paper MLP (3 x 300 units)", f"Baseline (1 x {baseline_units} units)"],
        horizontal=True,
    )

    with st.container(border=True):
        st.markdown("**Demographics**")
        sex_column, age_column, education_column = st.columns(3, gap="large")
        with sex_column:
            sex = st.radio(
                "Sex",
                ["Female", "Male"],
                index=int(medians["male"]),
                horizontal=True,
            )
        with age_column:
            age = st.number_input(
                "Age (years)", min_value=20.0, max_value=100.0,
                value=float(medians["age"]), step=1.0, format="%.0f",
            )
        with education_column:
            education = st.selectbox(
                "Education", [1, 2, 3, 4], index=int(medians["education"]) - 1,
            )
            st.caption("Coded 1 to 4 as in the dataset.")

    with st.container(border=True):
        st.markdown("**Habits and history**")
        history_left, history_right = st.columns(2, gap="large")
        with history_left:
            current_smoker = st.radio(
                "Current smoker",
                ["No", "Yes"],
                index=int(medians["currentSmoker"]),
                horizontal=True,
            )
            cigs_per_day = st.number_input(
                "Cigarettes per day", min_value=0.0, max_value=70.0,
                value=float(medians["cigsPerDay"]), step=1.0, format="%.0f",
            )
            bp_meds = st.radio(
                "Blood pressure medication",
                ["No", "Yes"],
                index=int(medians["BPMeds"]),
                horizontal=True,
            )
        with history_right:
            prevalent_stroke = st.radio(
                "Previous stroke",
                ["No", "Yes"],
                index=int(medians["prevalentStroke"]),
                horizontal=True,
            )
            prevalent_hyp = st.radio(
                "Hypertension",
                ["No", "Yes"],
                index=int(medians["prevalentHyp"]),
                horizontal=True,
            )
            diabetes = st.radio(
                "Diabetes",
                ["No", "Yes"],
                index=int(medians["diabetes"]),
                horizontal=True,
            )

    with st.container(border=True):
        st.markdown("**Clinical measurements**")
        measurement_left, measurement_right = st.columns(2, gap="large")
        with measurement_left:
            total_cholesterol = st.number_input(
                "Total cholesterol (mg/dL)", min_value=80.0, max_value=600.0,
                value=float(medians["totChol"]), step=1.0, format="%.0f",
            )
            systolic_bp = st.number_input(
                "Systolic blood pressure (mmHg)", min_value=60.0, max_value=300.0,
                value=float(medians["sysBP"]), step=1.0, format="%.0f",
            )
            diastolic_bp = st.number_input(
                "Diastolic blood pressure (mmHg)", min_value=30.0, max_value=200.0,
                value=float(medians["diaBP"]), step=1.0, format="%.0f",
            )
        with measurement_right:
            bmi = st.number_input(
                "BMI (kg/m2)", min_value=10.0, max_value=80.0,
                value=float(medians["BMI"]), step=0.1, format="%.1f",
            )
            heart_rate = st.number_input(
                "Heart rate (bpm)", min_value=30.0, max_value=220.0,
                value=float(medians["heartRate"]), step=1.0, format="%.0f",
            )
            glucose = st.number_input(
                "Glucose (mg/dL)", min_value=30.0, max_value=500.0,
                value=float(medians["glucose"]), step=1.0, format="%.0f",
            )

    submitted = st.form_submit_button("Compute score")

if submitted:
    model_name = "baseline" if selected_model.startswith("Baseline") else "paper"
    raw_values = [
        int(sex == "Male"), age, education, int(current_smoker == "Yes"),
        cigs_per_day, int(bp_meds == "Yes"), int(prevalent_stroke == "Yes"),
        int(prevalent_hyp == "Yes"), int(diabetes == "Yes"),
        total_cholesterol, systolic_bp, diastolic_bp, bmi, heart_rate, glucose,
    ]
    probability = predict_probability(raw_values, model_name)
    threshold = get_threshold(model_name)
    test_roc_auc = BASELINE_TEST_ROC_AUC if model_name == "baseline" else PAPER_TEST_ROC_AUC
    with st.container(border=True):
        st.write(f"Model: {selected_model}")
        score_column, label_column = st.columns([1, 1.4], gap="large")
        with score_column:
            st.metric("Model score", f"{probability * 100:.1f}%")
        with label_column:
            label = "Yes" if predict_decision(probability, model_name) else "No"
            st.metric("Predicted class · TenYearCHD", label)
            st.caption(f"Decision threshold: {threshold:.2f}")
        st.caption(
            "The threshold was tuned on the validation set to balance precision and recall. "
            "The score is not guaranteed to be a calibrated probability. "
            "This is an educational demo, not medical advice. "
            f"Test ROC-AUC: {test_roc_auc:.4f}."
        )
