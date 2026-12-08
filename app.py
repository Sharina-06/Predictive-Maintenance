import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ AI-Based Predictive Maintenance")
st.write("Machine Failure Prediction Dashboard")

# Load trained models
MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models"
)

@st.cache_resource
def load_models():
    return {
        "Random Forest": joblib.load(
            os.path.join(MODEL_DIR, "random_forest.pkl")
        ),
        "XGBoost": joblib.load(
            os.path.join(MODEL_DIR, "xgboost.pkl")
        ),
        "SVM": joblib.load(
            os.path.join(MODEL_DIR, "svm.pkl")
        )
    }

try:
    models = load_models()
    st.success("All three ML models loaded successfully!")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

st.subheader("Enter Machine Sensor Values")

col1, col2 = st.columns(2)

with col1:
    air_temp = st.number_input(
        "Air Temperature (K)",
        min_value=250.0,
        max_value=350.0,
        value=300.0
    )

    process_temp = st.number_input(
        "Process Temperature (K)",
        min_value=250.0,
        max_value=400.0,
        value=310.0
    )

    rotational_speed = st.number_input(
        "Rotational Speed (rpm)",
        min_value=0,
        max_value=5000,
        value=1500
    )

with col2:
    torque = st.number_input(
        "Torque (Nm)",
        min_value=0.0,
        max_value=200.0,
        value=40.0
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        min_value=0,
        max_value=500,
        value=100
    )

selected_model = st.selectbox(
    "Select ML Model",
    list(models.keys())
)

if st.button("Predict Machine Failure"):

    input_data = pd.DataFrame(
        [[air_temp, process_temp,
          rotational_speed, torque, tool_wear]],
        columns=[
            "Air temperature K",
            "Process temperature K",
            "Rotational speed rpm",
            "Torque Nm",
            "Tool wear min"
        ]
    )

    model = models[selected_model]

    prediction = model.predict(input_data)[0]

    probability = None

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Machine Failure Predicted!")
    else:
        st.success("✅ No Machine Failure Predicted")

    if probability is not None:
        st.metric(
            "Predicted Failure Probability",
            f"{probability * 100:.2f}%"
        )

    st.info(
        f"Selected Model: {selected_model}"
    )

st.caption(
    "Academic project - AI-Based Predictive Maintenance"
)