from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "rf_pipeline.pkl"


@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


artifact = load_artifact()
model = artifact["model"]
scaler = artifact["scaler"]

FEATURE_NAMES = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_blood_pressure",
    "cholesterol",
    "fasting_blood_sugar",
    "ecg",
    "max_heart_rate",
    "exercise_induced_chest_pain",
    "st_depression",
    "st_slope",
    "stained_blood_vessels",
    "blood_disorder",
]

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="heart",
    layout="wide",
)

st.title("Heart Disease Prediction")
st.write(
    "Enter patient information to estimate the likelihood of heart disease "
    "using the saved random forest model."
)

with st.sidebar:
    st.header("Patient information")
    age = st.number_input("Age", min_value=1, max_value=120, value=52)
    sex = st.selectbox("Sex", options=[(1, "Male"), (0, "Female")], format_func=lambda x: x[1])[0]
    chest_pain_type = st.selectbox(
        "Chest pain type",
        options=[(0, "Typical angina"), (1, "Atypical angina"), (2, "Non-anginal pain"), (3, "Asymptomatic")],
        format_func=lambda x: x[1],
    )[0]
    resting_blood_pressure = st.number_input(
        "Resting blood pressure (mm Hg)", min_value=50, max_value=250, value=125
    )
    cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=50, max_value=600, value=212)
    fasting_blood_sugar = st.selectbox(
        "Fasting blood sugar > 120 mg/dl",
        options=[(0, "No"), (1, "Yes")],
        format_func=lambda x: x[1],
    )[0]
    ecg = st.selectbox(
        "Resting ECG",
        options=[(0, "Normal"), (1, "ST-T abnormality"), (2, "Left ventricular hypertrophy")],
        format_func=lambda x: x[1],
    )[0]
    max_heart_rate = st.number_input(
        "Maximum heart rate achieved", min_value=60, max_value=220, value=168
    )
    exercise_induced_chest_pain = st.selectbox(
        "Exercise-induced chest pain",
        options=[(0, "No"), (1, "Yes")],
        format_func=lambda x: x[1],
    )[0]
    st_depression = st.number_input(
        "ST depression", min_value=0.0, max_value=10.0, value=1.0, step=0.1
    )
    st_slope = st.selectbox(
        "ST slope",
        options=[(0, "Upsloping"), (1, "Flat"), (2, "Downsloping")],
        format_func=lambda x: x[1],
    )[0]
    stained_blood_vessels = st.selectbox(
        "Stained blood vessels",
        options=[0, 1, 2, 3],
    )
    blood_disorder = st.selectbox(
        "Blood disorder",
        options=[(0, "Normal"), (1, "Fixed defect"), (2, "Reversible defect"), (3, "Unknown")],
        format_func=lambda x: x[1],
    )[0]

patient = pd.DataFrame(
    [[
        age,
        sex,
        chest_pain_type,
        resting_blood_pressure,
        cholesterol,
        fasting_blood_sugar,
        ecg,
        max_heart_rate,
        exercise_induced_chest_pain,
        st_depression,
        st_slope,
        stained_blood_vessels,
        blood_disorder,
    ]],
    columns=FEATURE_NAMES,
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Patient summary")
    st.dataframe(patient, use_container_width=True)

with col2:
    st.subheader("Prediction")
    if st.button("Predict heart disease", type="primary", use_container_width=True):
        model_input = patient.copy()
        scaled_columns = list(scaler.feature_names_in_)
        model_input[scaled_columns] = scaler.transform(patient[scaled_columns])
        prediction = int(model.predict(model_input)[0])
        probability = model.predict_proba(model_input)[0]

        if prediction == 1:
            st.error("The model predicts heart disease.")
        else:
            st.success("The model predicts no heart disease.")

        probability_by_class = {
            str(label): float(probability[index])
            for index, label in enumerate(model.classes_)
        }
        st.metric(
            "Predicted probability",
            f"{probability_by_class.get(str(prediction), 0.0):.1%}",
        )
        st.caption(
            "This application supports analysis only and does not replace "
            "professional medical advice."
        )
