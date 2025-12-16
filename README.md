# 🏦 Loan Approval Prediction System

An end-to-end machine learning system that predicts loan approval decisions using applicant financial and demographic data.  
The project includes model training, explainable AI, and an interactive web application deployed using Streamlit.

---

## 🚀 Project Overview

Banks and fintech companies evaluate multiple factors before approving a loan.  
This project automates that decision-making process using supervised machine learning while maintaining transparency through explainable AI.

---

## 📊 Dataset

- Source: Kaggle – Loan Prediction Dataset
- Rows: 614
- Target Variable: `Loan_Status` (Approved / Rejected)

### Key Features:
- Applicant Income
- Co-applicant Income
- Loan Amount
- Loan Term
- Credit History
- Education, Employment, Property Area

> **Note:** Identifier columns such as `Loan_ID` were removed to prevent data leakage.

---

## 🛠️ ML Pipeline

1. Data Cleaning & Missing Value Imputation  
2. Feature Engineering  
   - Total Income
   - Log-scaled Loan Amount
3. One-hot Encoding (Categorical Features)
4. Feature Scaling
5. Model Training
   - Logistic Regression (baseline)
   - Random Forest (final model)

---

## 📈 Model Performance

- **Validation Accuracy:** ~86%
- **ROC-AUC Score:** ~0.85

Random Forest was selected due to its ability to capture non-linear feature interactions.

---

## 🔍 Explainable AI (SHAP)

To ensure transparency, SHAP (SHapley Additive exPlanations) was used to explain model decisions.

### What SHAP Shows:
- Which features influenced approval or rejection
- Direction and magnitude of impact
- Feature-level contributions for individual predictions

Example insights:
- Higher total income increases approval probability
- Positive credit history strongly supports approval
- Larger loan amounts may reduce approval chances

SHAP visualizations are saved in the `/images` folder for reproducibility.

---

## 🌐 Interactive Web App (Streamlit)

The Streamlit app allows users to:
- Simulate loan applications
- Adjust approval threshold
- View approval probability and risk category
- Understand *why* a decision was made using SHAP explanations

---

## ⚠️ Disclaimer

This system is intended as a **decision-support tool**.  
Predictions should not be used as the sole basis for loan approval decisions.

---

## 🧑‍💻 Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- SHAP
- Streamlit
- Matplotlib

---

## 🔗 Live Demo
(Added after deployment)
