import streamlit as st
import joblib 
import pandas as pd
import numpy as np

# load the model and label encoder
model = joblib.load("employee_attrition_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")
feature_columns = joblib.load("feature_columns.pkl")

# setup the streamlit app
st.title("Employee Attrition Prediction")
st.markdown("Enter the employee details to predict whether they are likely to leave the company")

# sidebar
st.sidebar.title("Employee Details")
st.sidebar.markdown("Fill in the employee information below.")

def user_input_features():
    inputs = {}
    inputs['Age'] = st.sidebar.number_input("Age", min_value=18, max_value=65, value=30)
    inputs["MonthlyIncome"] = st.sidebar.number_input("Monthly Income", min_value=1000, max_value=20000, value=5000)
    inputs["JobSatisfaction"] = st.sidebar.selectbox("Job Satisfaction", [1, 2, 3, 4])
    inputs["OverTime"] = st.sidebar.selectbox("Over Time", ["Yes", "No"])   # FIXED HERE
    inputs["DistanceFromHome"] = st.sidebar.number_input("Distance From Home", min_value=0, max_value=50, value=10)

    data = {}
    for feat in feature_columns:
        if feat in inputs:
            data[feat] = inputs[feat]
        else:
            data[feat] = 0   # default value for missing features

    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

# encode the 'OverTime' feature only if present
if "OverTime" in input_df.columns:
    input_df["OverTime"] = label_encoder["OverTime"].transform(input_df["OverTime"])

# make predictions
if st.button("Predict Attrition"):
    prediction = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)

    st.subheader("Prediction")

    if prediction == 1:
        st.error("The employee is likely to leave the company")
    else:
        st.success("The employee is likely to stay in the company")

    st.subheader("Prediction Probability")
    st.write(f"Probability of leaving: {prediction_proba[0][1]:.2f}")
    st.write(f"Probability of staying: {prediction_proba[0][0]:.2f}")