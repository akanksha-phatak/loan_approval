# 🏦 Loan Approval Prediction System

An end-to-end machine learning application that predicts whether a loan application will be approved based on applicant financial and credit-related details.  
The project also includes **model explainability (SHAP)** and a **deployed Streamlit web app** for real-time predictions.

---

## 🚀 Live Demo
👉 Streamlit App: <PASTE YOUR STREAMLIT LINK HERE>

---

## 📌 Problem Statement
Manual loan approval processes are time-consuming and subjective.  
This project automates loan approval decisions using supervised machine learning, while also explaining *why* a particular decision was made.

---

## 🧠 Solution Overview
- Built a classification model to predict loan approval
- Focused on **financial and credit-relevant features** to reduce noise and bias
- Deployed an interactive web app for real-time predictions
- Added explainability using SHAP to make predictions transparent

---

## 📊 Dataset
- Source: Public loan approval dataset (Kaggle / Analytics Vidhya)
- Files stored under the `data/` directory
- Records: ~600 loan applications
- Target Variable: `Loan_Status` (Approved / Rejected)

---

## ⚙️ Machine Learning Pipeline
1. Data loading and cleaning  
2. Exploratory Data Analysis (EDA)  
3. Feature engineering:
   - TotalIncome
   - Log-transformed LoanAmount  
4. Encoding categorical variables  
5. Feature scaling  
6. Model training and evaluation  

---

## 🧪 Models Used
- Logistic Regression (baseline)
- **Random Forest Classifier (final model)**

---

## 📈 Model Performance
- Validation Accuracy: ~86%
- ROC-AUC Score: ~0.85

---

## 🔍 Explainability (SHAP)
- Integrated SHAP to explain individual predictions
- Visualizes top features influencing approval or rejection
- Improves transparency and trust in model decisions

---

## 🖥️ Web Application (Streamlit)
Key features:
- Clean form-based UI (no increment buttons)
- Uses only model-relevant features
- Adjustable approval threshold
- Real-time prediction
- “Why this decision?” section with SHAP visualization

---

## 📷 Visual Outputs
The `images/` directory contains:
- SHAP feature importance plots
- Model evaluation visualizations
- Supporting EDA figures

---

## 🛠️ Tech Stack
- Python  
- Pandas, NumPy  
- Scikit-learn  
- SHAP  
- Streamlit  
- Git & GitHub  

---

## 📁 Project Structure
loan_approval/
│
├── data/
│ └── loan_data.csv
│
├── images/
│ └── *.png
│
├── demo/
│ └── app.py # Streamlit application
│
├── models/
│ └── loan_approval_model.joblib
│
├── src/
│ └── loan_approval_eda_and_model.py
│
├── README.md
├── requirements.txt


---

## 🎯 Business Impact
- Automates loan approval decisions
- Reduces manual effort and bias
- Improves transparency in banking and fintech workflows

---

## 👩‍💻 Author
**Akanksha Phatak**
