# =====================================
# Loan Approval Prediction - Streamlit
# =====================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib.pyplot as plt

# -------------------------------
# Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "loan_approval_model.joblib")
IMG_DIR = os.path.join(BASE_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)

# -------------------------------
# Load model
# -------------------------------
model_data = joblib.load(MODEL_PATH)
model = model_data["model"]
scaler = model_data["scaler"]
columns = model_data["columns"]

explainer = shap.TreeExplainer(model)

# -------------------------------
# Human-readable feature names
# -------------------------------
FEATURE_NAME_MAP = {
    "ApplicantIncome": "Applicant Income",
    "CoapplicantIncome": "Co-applicant Income",
    "TotalIncome": "Total Household Income",
    "LoanAmount": "Loan Amount",
    "LoanAmount_log": "Loan Amount",
    "Loan_Amount_Term": "Loan Term",
    "Credit_History": "Credit History",
    "Gender_Male": "Gender",
    "Married_Yes": "Marital Status",
    "Dependents_1": "Dependents",
    "Dependents_2": "Dependents",
    "Dependents_3+": "Dependents",
    "Education_Not Graduate": "Education Level",
    "Self_Employed_Yes": "Employment Type",
    "Property_Area_Urban": "Property Area",
    "Property_Area_Semiurban": "Property Area",
    }

def prettify_feature_names(features):
    return [FEATURE_NAME_MAP.get(f, f) for f in features]

# -------------------------------
# App UI
# -------------------------------
st.set_page_config(page_title="Loan Approval Prediction", layout="centered")
st.title("🏦 Loan Approval Prediction System")

threshold = st.slider("Approval Threshold", 0.3, 0.7, 0.5, 0.05)

# -------------------------------
# Inputs
# -------------------------------
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["No", "Yes"])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

app_income = st.number_input("Applicant's Annual Income", min_value=0, value=5000)
coapp_income = st.number_input("Coapplicant's Annual Income", min_value=0, value=0)
loan_amount = st.number_input("Loan Amount", min_value=0, value=150)
loan_term = st.number_input("Loan Term (months)", min_value=12, value=360)
credit_history = st.selectbox("Credit History", [1.0, 0.0])

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict Loan Approval"):
    df = pd.DataFrame([{
        "Gender": gender,
        "Married": married,
        "Dependents": dependents,
        "Education": education,
        "Self_Employed": self_employed,
        "ApplicantIncome": app_income,
        "CoapplicantIncome": coapp_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_area
    }])

    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["LoanAmount_log"] = np.log1p(df["LoanAmount"])

    df_encoded = pd.get_dummies(df, drop_first=True)
    df_encoded = df_encoded.reindex(columns=columns, fill_value=0)

    df_scaled = scaler.transform(df_encoded)

    prob = model.predict_proba(df_scaled)[0][1]
    decision = "APPROVED ✅" if prob >= threshold else "REJECTED ❌"

    if prob >= 0.7:
        risk = "Low Risk 🟢"
    elif prob >= threshold:
        risk = "Medium Risk 🟡"
    else:
        risk = "High Risk 🔴"

    st.subheader(f"Decision: {decision}")
    st.write(f"Approval Probability: **{prob:.2%}**")
    st.write(f"Applicant Risk Level: **{risk}**")

    # -------------------------------
    # Explainability
    # -------------------------------
    with st.expander("Why this decision?"):
        shap_vals = explainer.shap_values(df_encoded)
        shap_vals = shap_vals[1] if isinstance(shap_vals, list) else shap_vals
        shap_vals = np.array(shap_vals).flatten()[:len(columns)]

        impacts = sorted(
            zip(columns, shap_vals),
            key=lambda x: abs(x[1]),
            reverse=True
        )

        st.write("### Top contributing factors:")
        for feat, impact in impacts[:3]:
            name = FEATURE_NAME_MAP.get(feat, feat)
            direction = "increased" if impact > 0 else "decreased"
            st.write(f"- **{name}** {direction} approval probability")

        fig, ax = plt.subplots(figsize=(6,4))
        pretty_features = prettify_feature_names(columns)

        shap.bar_plot(
            shap_vals,
            feature_names=pretty_features,
            max_display=10,
            show=False
        )

        plt.tight_layout()
        plt.savefig(os.path.join(IMG_DIR, "shap_feature_importance.png"), dpi=150)
        plt.close()
        st.pyplot(fig)

# -------------------------------
# Disclaimer
# -------------------------------
st.markdown("---")
st.caption(
    "⚠️ This tool provides ML-based decision support and should not be used "
    "as the sole basis for loan approval."
)
