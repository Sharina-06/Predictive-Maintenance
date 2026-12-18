import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Get project folders
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "models"

# Page settings
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.title("ML Based Predictive Maintenance")
st.write("Predict whether a machine is likely to fail using machine sensor values.")

# Load available models
@st.cache_resource
def load_models():
    loaded_models = {}

    model_files = {
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl",
        "SVM": "svm.pkl"
    }

    for model_name, filename in model_files.items():
        model_path = MODEL_DIR / filename

        if model_path.exists():
            loaded_models[model_name] = joblib.load(model_path)

    return loaded_models


models = load_models()

# Check models
if not models:
    st.error("No trained models found. Please check your models folder.")
    st.stop()

st.success("Models loaded successfully!")

# Select model
st.subheader("Select Machine Learning Model")

model_name = st.selectbox(
    "Choose a model",
    list(models.keys())
)

# Sensor inputs
st.subheader("Enter Machine Sensor Values")

col1, col2 = st.columns(2)

with col1:
    air = st.number_input(
        "Air Temperature (K)",
        value=300.0
    )

    process = st.number_input(
        "Process Temperature (K)",
        value=310.0
    )

    speed = st.number_input(
        "Rotational Speed (rpm)",
        value=1500
    )

with col2:
    torque = st.number_input(
        "Torque (Nm)",
        value=40.0
    )

    wear = st.number_input(
        "Tool Wear (minutes)",
        value=100
    )

# Prediction
if st.button("Predict Machine Failure"):

    input_data = pd.DataFrame(
        [[air, process, speed, torque, wear]],
        columns=[
            "Air temperature K",
            "Process temperature K",
            "Rotational speed rpm",
            "Torque Nm",
            "Tool wear min"
        ]
    )

    try:
        prediction = models[model_name].predict(input_data)

        st.subheader("Prediction Result")

        if prediction[0] == 1:
            st.error("Machine Failure Predicted!")
        else:
            st.success("Machine is Operating Normally")

    except Exception as e:
        st.error(f"Prediction Error: {e}")