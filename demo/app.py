import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib.pyplot as plt

# ----------------------------------
# App config
# ----------------------------------
st.set_page_config(page_title="Loan Approval Predictor", layout="centered")

# ----------------------------------
# Paths
# ----------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "loan_approval_model.joblib")

# ----------------------------------
# Load model
# ----------------------------------
model_data = joblib.load(MODEL_PATH)
model = model_data["model"]
scaler = model_data["scaler"]
columns = model_data["columns"]

# ----------------------------------
# Feature name mapping
# ----------------------------------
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
}

def prettify_feature_names(features):
    return [FEATURE_NAME_MAP.get(f, f) for f in features]

# ----------------------------------
# UI
# ----------------------------------
st.title("🏦 Loan Approval Prediction System")
st.markdown(
    "Fill in applicant details and click **Predict Loan Approval** to see the decision and explanation."
)

# =========================================================
# SECTION 1: APPLICANT PROFILE
# =========================================================
st.subheader("👤 Applicant Profile")

gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Marital Status", ["Married", "Not Married"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])

# =========================================================
# SECTION 2: FINANCIAL INFORMATION
# =========================================================
st.subheader("💰 Financial Information")

applicant_income = st.text_input(
    "Applicant's Annual Income",
    placeholder="e.g. 50000"
)

coapplicant_income = st.text_input(
    "Co-applicant's Annual Income",
    placeholder="e.g. 20000 or 0 if none"
)

loan_amount = st.text_input(
    "Loan Amount",
    placeholder="e.g. 150000"
)

loan_term = st.selectbox(
    "Loan Term (months)",
    [12, 24, 36, 48, 60, 84, 120]
)

# =========================================================
# SECTION 3: CREDIT INFORMATION
# =========================================================
st.subheader("📊 Credit Information")

credit_history = st.selectbox(
    "Credit History",
    ["Good (1)", "Bad (0)"]
)

# =========================================================
# SECTION 4: BANK POLICY
# =========================================================
st.subheader("🏦 Bank Policy")

threshold = st.slider(
    "Approval Threshold (Risk Appetite)",
    0.30, 0.80, 0.50, 0.05
)

# =========================================================
# ACTION BUTTON
# =========================================================
predict_clicked = st.button("🔍 Predict Loan Approval")

# =========================================================
# RUN MODEL ONLY AFTER BUTTON CLICK
# =========================================================
if predict_clicked:

    if not applicant_income or not loan_amount:
        st.error("Please fill in all required financial fields.")
        st.stop()

    try:
        applicant_income = float(applicant_income)
        coapplicant_income = float(coapplicant_income) if coapplicant_income else 0.0
        loan_amount = float(loan_amount)
    except ValueError:
        st.error("Please enter valid numeric values.")
        st.stop()

    credit_history_val = 1 if credit_history.startswith("Good") else 0

    # Prepare input
    input_dict = {
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history_val,
        "Gender_Male": 1 if gender == "Male" else 0,
        "Married_Yes": 1 if married == "Yes" else 0,
        "Dependents_1": 1 if dependents == "1" else 0,
        "Dependents_2": 1 if dependents == "2" else 0,
        "Dependents_3+": 1 if dependents == "3+" else 0,
    }

    df_input = pd.DataFrame([input_dict])
    df_input["TotalIncome"] = df_input["ApplicantIncome"] + df_input["CoapplicantIncome"]
    df_input["LoanAmount_log"] = np.log1p(df_input["LoanAmount"])

    df_input = df_input.reindex(columns=columns, fill_value=0)
    df_scaled = scaler.transform(df_input)

    # Prediction
    prob = model.predict_proba(df_scaled)[0][1]
    decision = "APPROVED ✅" if prob >= threshold else "REJECTED ❌"

    st.subheader(f"Decision: {decision}")
    st.write(f"Approval Probability: **{prob * 100:.2f}%**")

    # =====================================================
    # SHAP EXPLANATION
    # =====================================================
    with st.expander("Why this decision?"):

        explainer = shap.TreeExplainer(model)
        shap_values = explainer(df_scaled)

        # Get SHAP values for the single prediction
        shap_df = pd.DataFrame(
            shap_values.values,
            columns=shap_values.feature_names
        )

        # Convert to long format
        shap_long = shap_df.T.reset_index()
        shap_long.columns = ["feature_raw", "shap_value"]

        # Clean feature names
        shap_long["feature_clean"] = shap_long["feature_raw"].apply(
            lambda x: FEATURE_NAME_MAP.get(x, x)
        )

        # Aggregate one-hot encoded features
        shap_agg = (
            shap_long
            .groupby("feature_clean", as_index=False)["shap_value"]
            .sum()
        )

        shap_agg["abs_impact"] = shap_agg["shap_value"].abs()
        shap_agg = shap_agg.sort_values("abs_impact", ascending=False).head(10)

        # Plot
        plt.figure(figsize=(7, 4))
        colors = shap_agg["shap_value"].apply(
            lambda x: "red" if x > 0 else "blue"
        )

        plt.barh(
            shap_agg["feature_clean"],
            shap_agg["shap_value"],
            color=colors
        )

        plt.xlabel("Impact on Approval Decision")
        plt.title("Top Factors Influencing Loan Approval")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        st.pyplot(plt)




# ----------------------------------
# Disclaimer
# ----------------------------------
st.markdown(
    "_This system is a decision-support tool and should not be used as the sole basis for loan approval._"
)
