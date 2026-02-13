import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("fraud_model.pkl")

st.title("💳 UPI Fraud Detection System")

st.write("Enter transaction details:")

amount = st.number_input("Amount", 0.0)
hour = st.number_input("Hour of transaction (0-23)", 0)
device_score = st.number_input("Device trust score (0-1)", 0.0)
location_score = st.number_input("Location trust score (0-1)", 0.0)

if st.button("Check Transaction"):

    txn = np.array([[amount, hour, device_score, location_score]])
    result = model.predict(txn)

    if result[0] == 1:
        st.error("⚠ Fraud Transaction Detected!")
    else:
        st.success("✅ Genuine Transaction")
