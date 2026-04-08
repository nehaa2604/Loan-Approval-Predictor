# app.py

import streamlit as st
import pandas as pd
import pickle
import altair as alt

# -----------------------------
# Load trained pipeline
# -----------------------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)  # full pipeline: preprocessing + model

# Set page config
st.set_page_config(page_title="Loan Approval Predictor", layout="centered")

# -----------------------------
# App Title
# -----------------------------
st.title("🏦 Loan Approval Predictor")
st.markdown("Predict whether a loan will be approved or rejected based on applicant details.")

# -----------------------------
# User Inputs
# -----------------------------
st.header("Enter Applicant Details")

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])
applicant_income = st.number_input("Applicant Income", min_value=0, step=500)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0, step=500)
loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0.0, step=1.0)
loan_amount_term = st.number_input("Loan Amount Term (in months)", min_value=0.0, step=12.0)
credit_history = st.selectbox("Credit History", [1.0, 0.0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

# -----------------------------
# Prepare Input DataFrame
# -----------------------------
input_dict = {
    "Gender": gender,
    "Married": married,
    "Dependents": dependents,
    "Education": education,
    "Self_Employed": self_employed,
    "ApplicantIncome": applicant_income,
    "CoapplicantIncome": coapplicant_income,
    "LoanAmount": loan_amount,
    "Loan_Amount_Term": loan_amount_term,
    "Credit_History": credit_history,
    "Property_Area": property_area
}

input_df = pd.DataFrame([input_dict])

# -----------------------------
# Predict Button
# -----------------------------
if st.button("Predict Loan Status"):
    try:
        # Directly pass raw DataFrame to pipeline
        prediction = model.predict(input_df)[0]
        prediction_proba = model.predict_proba(input_df)[0]

        # -----------------------------
        # Display Result
        # -----------------------------
        st.header("Prediction Result")
        if prediction == "Y" or prediction == 1:
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Rejected")

        # -----------------------------
        # Probability Bar Chart
        # -----------------------------
        st.header("Probability of Approval")
        prob_df = pd.DataFrame({
            'Status': ['Approved', 'Rejected'],
            'Probability': [prediction_proba[1], prediction_proba[0]]
        })

        chart = alt.Chart(prob_df).mark_bar().encode(
            x='Status',
            y='Probability',
            color='Status'
        )

        st.altair_chart(chart, use_container_width=True)
        st.write(f"Loan Approved Probability: {prediction_proba[1]*100:.2f}%")
        st.write(f"Loan Rejected Probability: {prediction_proba[0]*100:.2f}%")

    except Exception as e:
        st.error(f"Error in prediction: {e}")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
