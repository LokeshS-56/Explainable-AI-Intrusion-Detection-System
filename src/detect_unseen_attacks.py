
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load training and testing datasets
X_train = pd.read_csv("dataset/CICIDS2017/X_train.csv")
X_test = pd.read_csv("dataset/CICIDS2017/X_test.csv")

y_train = pd.read_csv("dataset/CICIDS2017/y_train.csv").iloc[:, 0]
y_test = pd.read_csv("dataset/CICIDS2017/y_test.csv").iloc[:, 0]

# Verify labels
print("Training label distribution:")
print(y_train.value_counts())

# Select only BENIGN training records
X_benign = X_train.loc[y_train == 0].copy()

print("\nBenign training records:", len(X_benign))

# Clean infinite values
X_benign = X_benign.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

# Build anomaly detection pipeline
anomaly_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("detector", IsolationForest(
        n_estimators=150,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining Isolation Forest...")

# Train using BENIGN traffic only
anomaly_model.fit(X_benign)

print("Training completed!")

# Predict test traffic
print("\nAnalyzing network traffic...")

raw_predictions = anomaly_model.predict(X_test)

# Isolation Forest:
# 1 = Normal
# -1 = Anomaly

# Convert to IDS labels:
# 0 = Normal
# 1 = Anomaly

anomaly_predictions = (raw_predictions == -1).astype(int)

# Evaluate against known test labels
accuracy = accuracy_score(y_test, anomaly_predictions)

precision = precision_score(
    y_test, anomaly_predictions, zero_division=0
)

recall = recall_score(
    y_test, anomaly_predictions, zero_division=0
)

f1 = f1_score(
    y_test, anomaly_predictions, zero_division=0
)

cm = confusion_matrix(y_test, anomaly_predictions, labels=[0, 1])

print("\n===== UNSEEN TRAFFIC / ANOMALY REPORT =====")

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

# Generate detailed predictions
report = pd.DataFrame({
    "Actual_Label": y_test.values,
    "Anomaly_Prediction": anomaly_predictions,
    "Detection_Status": [
        "SUSPICIOUS" if p == 1 else "NORMAL"
        for p in anomaly_predictions
    ]
})

report.to_csv(
    "results/anomaly_detection_report.csv",
    index=False
)

# Save trained anomaly model
joblib.dump(
    anomaly_model,
    "models/isolation_forest_model.pkl"
)

print("\nIsolation Forest model saved!")
print("Anomaly report saved!")

