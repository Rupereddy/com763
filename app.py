import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
le_dict = joblib.load("encoders.pkl")

st.title("Disease Diagnosis Predictor")

st.write("Enter patient details to predict disease")

# Inputs
age = st.number_input("Age", min_value=0, max_value=120)

gender = st.selectbox("Gender", le_dict['Gender'].classes_)
sym1 = st.selectbox("Symptom 1", le_dict['Symptom_1'].classes_)
sym2 = st.selectbox("Symptom 2", le_dict['Symptom_2'].classes_)
sym3 = st.selectbox("Symptom 3", le_dict['Symptom_3'].classes_)

hr = st.number_input("Heart Rate (bpm)")
temp = st.number_input("Body Temperature (°C)")
oxy = st.number_input("Oxygen Saturation (%)")

severity = st.selectbox("Severity", le_dict['Severity'].classes_)

sys = st.number_input("Systolic Blood Pressure")
dia = st.number_input("Diastolic Blood Pressure")

# Prediction
if st.button("Predict"):

    # Encode inputs
    input_data = pd.DataFrame([[
        age,
        le_dict['Gender'].transform([gender])[0],
        le_dict['Symptom_1'].transform([sym1])[0],
        le_dict['Symptom_2'].transform([sym2])[0],
        le_dict['Symptom_3'].transform([sym3])[0],
        hr,
        temp,
        oxy,
        le_dict['Severity'].transform([severity])[0],
        sys,
        dia
    ]], columns=[
        'Age','Gender','Symptom_1','Symptom_2','Symptom_3',
        'Heart_Rate_bpm','Body_Temperature_C','Oxygen_Saturation_%',
        'Severity','Systolic','Diastolic'
    ])

    # Scale
    input_scaled = scaler.transform(input_data)

    # Predict
    pred = model.predict(input_scaled)

    # Decode output
    result = le_dict['Diagnosis'].inverse_transform(pred)

    st.success(f"Predicted Disease: {result[0]}")