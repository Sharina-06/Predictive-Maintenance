import streamlit as st
import pandas as pd
import joblib
import os
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide"
)

# Dashboard title
st.title("⚙️ Machine Learning-Based Industrial Equipment Failure Prediction And Predictive Maintenance System")
st.write("Predict industrial machine failures using machine learning.")

st.divider()

# Load available trained models
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_FOLDER = BASE_DIR / "models"

available_models = {}

if os.path.exists(MODEL_FOLDER):
    for file in os.listdir(MODEL_FOLDER):
        if file.endswith(".pkl"):
            model_name = file.replace(".pkl", "").replace("_", " ").title()
            available_models[model_name] = os.path.join(MODEL_FOLDER, file)

if not available_models:
    st.error("No trained models found!")
    st.info("Please run: python train_model.py")
    st.stop()

# Model selection
st.subheader("Select Machine Learning Model")

selected_model = st.selectbox(
    "Choose a trained model",
    list(available_models.keys())
)

# Machine input details
st.subheader("Enter Machine Parameters")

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
        max_value=150.0,
        value=40.0
    )

    tool_wear = st.number_input(
        "Tool Wear (min)",
        min_value=0,
        max_value=300,
        value=100
    )

st.divider()

# Prediction
if st.button("Predict Machine Failure", type="primary"):

    input_data = pd.DataFrame([{
    "Air temperature K": air_temp,
    "Process temperature K": process_temp,
    "Rotational speed rpm": rotational_speed,
    "Torque Nm": torque,
    "Tool wear min": tool_wear
}])

    try:
        model_path = available_models[selected_model]
        model = joblib.load(model_path)

        prediction = model.predict(input_data)[0]
        st.session_state.prediction_history.append({
    "Model": selected_model,
    "Air Temperature": air_temp,
    "Process Temperature": process_temp,
    "Rotational Speed": rotational_speed,
    "Torque": torque,
    "Tool Wear": tool_wear,
    "Prediction": (
        "Machine Failure" if prediction == 1
        else "No Machine Failure"
    )
})

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ Machine Failure Predicted!")
            st.warning(
                "Maintenance inspection is recommended. "
                "This is a model prediction, not a confirmed fault."
            )
        else:
            st.success("✅ No Machine Failure Predicted")
            st.info("The model predicts that the machine is operating normally.")

        # Display entered parameters
        st.subheader("Machine Readings")
        st.dataframe(input_data, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()

st.caption(
    "Final Year Project | Machine Learning-Based Predictive Maintenance System"
)
st.divider()

st.subheader("📊 Prediction History")

if st.session_state.prediction_history:
    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )
    st.dataframe(history_df, use_container_width=True)

    if st.button("Clear Prediction History"):
        st.session_state.prediction_history = []
        st.rerun()
else:
    st.info("No prediction history available yet.")
    # Model Performance Comparison

st.divider()
st.header("📊 Model Performance Comparison")

if os.path.exists("model_performance.csv"):

    performance = pd.read_csv("model_performance.csv")

    st.subheader("Performance Metrics")
    st.dataframe(performance, use_container_width=True)

    st.subheader("Model Comparison Chart")

    chart_data = performance.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ]

    st.bar_chart(chart_data)

else:
    st.warning(
        "Performance file not found. "
        "Please run train_model.py first."
    )