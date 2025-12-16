# =====================================
# Loan Approval - Training Script
# =====================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib
import os

# -------------------------------
# Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------
# Load data
# -------------------------------
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))

print("Train shape:", train.shape)

# -------------------------------
# Target encoding
# -------------------------------
train["Loan_Status"] = train["Loan_Status"].map({"Y": 1, "N": 0})

# -------------------------------
# Missing value handling
# -------------------------------
for col in ["Gender", "Married", "Self_Employed"]:
    train[col] = train[col].fillna(train[col].mode()[0])

train["Dependents"] = train["Dependents"].fillna("0")
train["LoanAmount"] = train["LoanAmount"].fillna(train["LoanAmount"].median())
train["Loan_Amount_Term"] = train["Loan_Amount_Term"].fillna(train["Loan_Amount_Term"].mode()[0])
train["Credit_History"] = train["Credit_History"].fillna(train["Credit_History"].mode()[0])

# -------------------------------
# Feature engineering
# -------------------------------
train["TotalIncome"] = train["ApplicantIncome"] + train["CoapplicantIncome"]
train["LoanAmount_log"] = np.log1p(train["LoanAmount"])

# -------------------------------
# Encoding
# -------------------------------
# ❌ REMOVE Loan_ID BEFORE ENCODING (CRITICAL)
train = train.drop(columns=["Loan_ID"], errors="ignore")

# Encoding
train_encoded = pd.get_dummies(train, drop_first=True)


# ❗ REMOVE Loan_ID (CRITICAL)
X = train_encoded.drop(columns=["Loan_Status", "Loan_ID"], errors="ignore")
y = train_encoded["Loan_Status"]

# -------------------------------
# Train / validation split
# -------------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------
# Scaling
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# -------------------------------
# Models
# -------------------------------
log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train_scaled, y_train)

rf_model = RandomForestClassifier(
    n_estimators=300,
    max_depth=6,
    random_state=42
)
rf_model.fit(X_train_scaled, y_train)

# -------------------------------
# Evaluation
# -------------------------------
rf_preds = rf_model.predict(X_val_scaled)
rf_probs = rf_model.predict_proba(X_val_scaled)[:, 1]

print("\nRandom Forest Accuracy:", accuracy_score(y_val, rf_preds))
print("ROC-AUC:", roc_auc_score(y_val, rf_probs))

# -------------------------------
# Save model
# -------------------------------
joblib.dump(
    {
        "model": rf_model,
        "scaler": scaler,
        "columns": X.columns.tolist()
    },
    os.path.join(MODEL_DIR, "loan_approval_model.joblib")
)

print("\nModel saved successfully.")
