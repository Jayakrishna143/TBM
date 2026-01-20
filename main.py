import streamlit as st
import numpy as np
import joblib
from tensorflow import keras

st.set_page_config(page_title="TBM Efficiency AI", layout="wide")

# Load trained artifacts
model = keras.models.load_model(r"C:\Users\jayak\Downloads\TBM\tbm_env\tbm_efficienc_lstm.keras")
scaler = joblib.load(r"C:\Users\jayak\Downloads\TBM\tbm_env\scaler.pkl")
geo_encoder = joblib.load(r"C:\Users\jayak\Downloads\TBM\tbm_env\geology_encoder.pkl")

seq_len = 60

# Sidebar navigation
page = st.sidebar.radio("Navigation", ["Project Overview", "Efficiency Prediction"])


# PAGE 1 ─ OVERVIEW
if page == "Project Overview":

    st.title("Tunnel Boring Machine Efficiency Prediction")

    st.markdown("""
This application predicts the operational efficiency of a Tunnel Boring Machine (TBM) using deep learning.

### Problem
TBM efficiency degrades under geological resistance, high vibration, torque overload, and energy inefficiency.  
Since efficiency is not directly measurable, it must be inferred from sensor signals.

### Approach
A time-series LSTM model learns mechanical stress patterns across geology and predicts efficiency from raw machine inputs.

### Inputs Used
RPM, Thrust, Torque, Power, Vibration, Geology

### Output
Predicted TBM efficiency (0–1 scale)

### Model
Two-layer LSTM trained on 60-minute operational windows.
""")


# PAGE 2 ─ PREDICTION
elif page == "Efficiency Prediction":

    st.title("Live TBM Efficiency Prediction")

    geology = st.selectbox("Geology Type", geo_encoder.classes_)

    rpm = st.number_input("RPM", 1.5, 5.0, 3.0)
    thrust = st.number_input("Thrust (kN)", 10000, 40000, 25000)
    torque = st.number_input("Torque", 5000, 40000, 15000)
    power = st.number_input("Power", 100, 5000, 2000)
    vibration = st.number_input("Vibration", 0.1, 10.0, 3.0)

    if st.button("Predict Efficiency"):

        # One-hot encode geology
        goe_encoded = geo_encoder.transform([geology])[0]

        # Construct single timestep feature vector
        row = np.hstack([rpm, thrust, torque, power, vibration, goe_encoded])

        # Repeat for full 60-min sequence
        seq = np.vstack([row] * 60)

        # Scale using training scaler
        seq_scaled = scaler.transform(seq)
        seq_scaled = np.expand_dims(seq_scaled, axis=0)

        # Predict
        pred = model.predict(seq_scaled)[0][0]

        st.metric("Predicted Efficiency", f"{pred:.3f}")
