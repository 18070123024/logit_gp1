import streamlit as st
import pandas as pd
import joblib

# =========================
# Load saved files
# =========================
model = joblib.load("model.pkl")
features = joblib.load("features.pkl")
education_mapping = joblib.load("education_mapping.pkl")
occupation_mapping = joblib.load("occupation_mapping.pkl")

st.set_page_config(page_title="Cross-Sell Prediction", layout="centered")

st.title("🏦 Retail Banking Cross-Sell Prediction")
st.write("Predict whether a customer is likely to accept a cross-sell offer.")

# =========================
# User Inputs
# =========================
st.subheader("Customer Details")

gender = st.selectbox("Gender", ["Male", "Female"])
education = st.selectbox("Education", list(education_mapping.keys()))
occupation = st.selectbox("Occupation", list(occupation_mapping.keys()))

avg_balance = st.number_input("Average Monthly Balance", min_value=0)
savings = st.selectbox("Savings Account", [0, 1])
credit_card = st.selectbox("Credit Card", [0, 1])
home_loan = st.selectbox("Home Loan", [0, 1])
personal_loan = st.selectbox("Personal Loan", [0, 1])
insurance = st.selectbox("Insurance", [0, 1])
mutual_fund = st.selectbox("Mutual Fund", [0, 1])
fd = st.selectbox("Fixed Deposit (FD)", [0, 1])

# =========================
# Prepare input dataframe
# =========================
input_data = pd.DataFrame([{
    'Gender': 0 if gender == "Male" else 1,
    'Education': education_mapping[education],
    'Occupation': occupation_mapping[occupation],
    'Avg_Monthly_Balance': avg_balance,
    'Savings_Account': savings,
    'Credit_Card': credit_card,
    'Home_Loan': home_loan,
    'Personal_Loan': personal_loan,
    'Insurance': insurance,
    'Mutual_Fund': mutual_fund,
    'FD': fd
}])

# =========================
# Prediction
# =========================
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.success(f"✅ Customer is likely to ACCEPT the cross-sell offer\n\nProbability: {probability:.2f}")
    else:
        st.error(f"❌ Customer is likely to REJECT the cross-sell offer\n\nProbability: {probability:.2f}")
