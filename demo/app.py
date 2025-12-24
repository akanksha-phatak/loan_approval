import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Approval Prediction",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
MODEL_PATH = "models/loan_approval_model.joblib"

model_data = joblib.load(MODEL_PATH)
model = model_data["model"]
scaler = model_data["scaler"]
columns = model_data["columns"]

# ---------------- FEATURE NAME CLEANUP ----------------
FEATURE_NAME_MAP = {
    "ApplicantIncome": "Applicant Income",
    "CoapplicantIncome": "Co-applicant Income",
    "LoanAmount": "Loan Amount",
    "Loan_Amount_Term": "Loan Term",
    "Credit_History": "Credit History",
    "Dependents": "Dependents",
    "TotalIncome": "Total Income",
    "LoanAmount_log": "Loan Amount (Log)",
    "Gender_Male": "Gender",
    "Married_Yes": "Married",
    "Education_Not Graduate": "Education",
    "Self_Employed_Yes": "Self Employed",
    "Property_Area_Urban": "Property Area",
    "Property_Area_Semiurban": "Property Area",
    "Property_Area_Rural": "Property Area",
}

def clean_feature_name(col):
    return FEATURE_NAME_MAP.get(col, col.replace("_", " "))

# ---------------- UI ----------------
st.title("🏦 Loan Approval Prediction System")
st.caption(
    "The model focuses on financial and credit-related factors that most influence loan approval."
)

st.write(
    "Fill in the applicant and loan details below to predict loan approval."
)

# ---------------- INPUT FORM ----------------
with st.form("loan_form"):

    st.subheader("👤 Applicant Information")

    applicant_income = st.text_input(
        "Applicant Income",
        placeholder="e.g. 5000"
    )

    coapplicant_income = st.text_input(
        "Co-applicant Income",
        placeholder="e.g. 2000"
    )

    dependents = st.selectbox(
        "Dependents",
        options=["0", "1", "2", "3+"]
    )

    credit_history = st.selectbox(
        "Credit History",
        options=[1.0, 0.0],
        format_func=lambda x: "Good" if x == 1.0 else "Bad"
    )

    st.subheader("📄 Loan Information")

    loan_amount = st.text_input(
        "Loan Amount",
        placeholder="e.g. 150"
    )

    loan_term = st.text_input(
        "Loan Term (months)",
        placeholder="e.g. 360"
    )

    st.subheader("⚙️ Decision Controls")

    threshold = st.slider(
        "Approval Threshold",
        min_value=0.30,
        max_value=0.70,
        value=0.50,
        step=0.05
    )

    submit = st.form_submit_button("Predict Loan Approval")

# ---------------- PREDICTION ----------------
if submit:
    try:
        applicant_income = float(applicant_income) if applicant_income else 0.0
        coapplicant_income = float(coapplicant_income) if coapplicant_income else 0.0
        loan_amount = float(loan_amount) if loan_amount else 0.0
        loan_term = float(loan_term) if loan_term else 0.0
    except ValueError:
        st.error("Please enter valid numeric values.")
        st.stop()

    # Feature engineering
    total_income = applicant_income + coapplicant_income
    loan_amount_log = np.log(loan_amount + 1)

    # Build input row
    input_dict = {col: 0 for col in columns}

    input_dict["ApplicantIncome"] = applicant_income
    input_dict["CoapplicantIncome"] = coapplicant_income
    input_dict["LoanAmount"] = loan_amount
    input_dict["Loan_Amount_Term"] = loan_term
    input_dict["Credit_History"] = credit_history
    input_dict["TotalIncome"] = total_income
    input_dict["LoanAmount_log"] = loan_amount_log

    # Dependents encoding (only if present in training columns)
dep_map = {
    "1": "Dependents_1",
    "2": "Dependents_2",
    "3+": "Dependents_3+"
}

if dependents in dep_map:
    dep_col = dep_map[dependents]
    if dep_col in input_dict:
        input_dict[dep_col] = 1


    input_df = pd.DataFrame([input_dict])
    input_scaled = scaler.transform(input_df)

    # Prediction
    prob = model.predict_proba(input_scaled)[0][1]
    decision = prob >= threshold

    # ---------------- RESULT ----------------
    st.subheader("📊 Prediction Result")

    if decision:
        st.success(f"✅ Loan Approved (Probability: {prob:.2f})")
    else:
        st.error(f"❌ Loan Rejected (Probability: {prob:.2f})")

    # ---------------- SHAP EXPLANATION ----------------
    with st.expander("Why this decision?"):

        explainer = shap.TreeExplainer(model)

        # SHAP values: (n_samples, n_features, n_classes)
        shap_values = explainer.shap_values(input_scaled)

        # Take sample 0, class 1 (Approved)
        shap_vals = shap_values[0][:, 1]

        shap_df = pd.DataFrame({
            "feature": columns,
            "shap_value": shap_vals
        })

        shap_df["feature_clean"] = shap_df["feature"].apply(clean_feature_name)

        shap_agg = (
            shap_df
            .groupby("feature_clean", as_index=False)["shap_value"]
            .sum()
        )

        shap_agg["abs"] = shap_agg["shap_value"].abs()
        shap_agg = shap_agg.sort_values("abs", ascending=False).head(10)

        # Plot
        plt.figure(figsize=(7, 4))
        colors = ["green" if v > 0 else "red" for v in shap_agg["shap_value"]]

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

        st.caption(
            "Positive values push the decision toward approval, "
            "negative values push it toward rejection."
        )
