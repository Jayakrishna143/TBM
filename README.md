# TBM Operational Efficiency Prediction using LSTM

## Overview
This project develops a deep learning model to estimate the operational efficiency of a Tunnel Boring Machine (TBM) from mechanical and geological signals. Efficiency is a critical performance indicator in tunneling operations but is not directly measurable in real time. The model learns machine behavior over time and predicts efficiency from raw sensor inputs.

A Streamlit dashboard is provided to run live predictions using the trained model.

---

## Problem Statement
Tunnel Boring Machines operate under highly variable geological and mechanical conditions. Over time:

- Cutter wear accumulates  
- Geological resistance increases energy demand  
- Vibration and torque rise in difficult ground  
- Penetration rate collapses under grinding conditions  

These effects reduce machine efficiency. In real tunneling operations, efficiency cannot be directly measured and must be inferred from sensor data. This project builds a predictive system to estimate efficiency from machine signals.

---

## Approach
- Modeled TBM operational behavior across different geology types  
- Captured nonlinear interactions between thrust, torque, vibration and power  
- Generated time-dependent degradation patterns  
- Built sliding windows (60 minutes) to represent machine history  
- Trained an LSTM network to predict efficiency from causal inputs only  
- Deployed the trained model using Streamlit for interactive inference  

---

## Model Inputs
The model uses the following causal features:

- RPM  
- Thrust  
- Torque  
- Power  
- Vibration  
- Geology (one-hot encoded)  

Each prediction uses the last **60 minutes** of machine data.

---

## Output
- TBM Operational Efficiency (continuous value between 0 and 1)

---

## Model Architecture
- 2-layer LSTM (128 → 64 units)  
- Dense layer (32 ReLU)  
- Output layer (Efficiency regression)  
- Early stopping + gradient clipping for stability  

---

## Saved Artifacts
Stored in `final_model/`:

- `tbm_efficiency_lstm.h5` → trained LSTM model  
- `scaler.pkl` → feature scaler  
- `geology_encoder.pkl` → geology encoder  

---

## Streamlit App
The dashboard provides:

- Project overview page  
- Live efficiency prediction page  
- User inputs for machine parameters and geology  
