
import os
import time
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

os.makedirs("results", exist_ok=True)

print("Loading trained models...")

# Load models
rf_model = joblib.load("models/random_forest_model.pkl")
if_model = joblib.load("models/isolation_forest_model.pkl")

# Load test dataset
X_test = pd.read_csv("dataset/CICIDS2017/X_test.csv")
y_test = pd.read_csv("dataset/CICIDS2017/y_test.csv").iloc[:, 0]

# Evaluate Random Forest
print("\nEvaluating Random Forest...")

start = time.perf_counter()
rf_predictions = rf_model.predict(X_test)
rf_time = time.perf_counter() - start

# Evaluate Isolation Forest
print("Evaluating Isolation Forest...")

start = time.perf_counter()
if_raw_predictions = if_model.predict(X_test)
if_time = time.perf_counter() - start

# Convert Isolation Forest output:
# 1 = normal, -1 = anomaly
if_predictions = (if_raw_predictions == -1).astype(int)

# Calculate metrics
def evaluate_model(name, actual, predicted, elapsed):

    cm = confusion_matrix(actual, predicted, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    return {
        "Model": name,
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1 Score": f1_score(
            actual, predicted, zero_division=0
        ),
        "False Positive Rate": (
            fp / (fp + tn) if (fp + tn) else 0
        ),
        "False Negative Rate": (
            fn / (fn + tp) if (fn + tp) else 0
        ),
        "Prediction Time (seconds)": elapsed
    }

results = pd.DataFrame([
    evaluate_model(
        "Random Forest", y_test, rf_predictions, rf_time
    ),
    evaluate_model(
        "Isolation Forest", y_test, if_predictions, if_time
    )
])

print("\n===== COMPLETE IDS EVALUATION =====")
print(results.to_string(index=False))

# Save evaluation
results.to_csv(
    "results/complete_system_evaluation.csv",
    index=False
)

print("\nEvaluation saved successfully!")
print("File: results/complete_system_evaluation.csv")
