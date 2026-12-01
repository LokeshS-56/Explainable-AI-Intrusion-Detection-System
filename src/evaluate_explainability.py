
import os
import time
import joblib
import pandas as pd
import shap

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Create results folder
os.makedirs("results", exist_ok=True)

# Load model and test data
model = joblib.load("models/random_forest_model.pkl")

X_test = pd.read_csv("dataset/CICIDS2017/X_test.csv")
y_test = pd.read_csv("dataset/CICIDS2017/y_test.csv").squeeze()

# Use a sample for explainability testing
X_sample = X_test.head(100)

print("Evaluating model performance...")

# Measure prediction time
start = time.perf_counter()
predictions = model.predict(X_test)
prediction_time = time.perf_counter() - start

# Calculate performance metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, average="weighted", zero_division=0
)
recall = recall_score(
    y_test, predictions, average="weighted", zero_division=0
)
f1 = f1_score(
    y_test, predictions, average="weighted", zero_division=0
)

# Measure SHAP explanation time
print("Measuring SHAP explanation time...")

start = time.perf_counter()

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

shap_time = time.perf_counter() - start

# Calculate explanation overhead
prediction_time_per_record = prediction_time / len(X_test)
shap_time_per_record = shap_time / len(X_sample)

overhead = (
    shap_time_per_record / prediction_time_per_record
    if prediction_time_per_record > 0 else 0
)

# Display results
print("\n===== MODEL AND EXPLAINABILITY EVALUATION =====")

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1 Score: {f1:.4f}")

print(f"\nPrediction Time: {prediction_time:.4f} seconds")
print(f"SHAP Explanation Time: {shap_time:.4f} seconds")

print(f"Prediction per record: {prediction_time_per_record:.6f} seconds")
print(f"Explanation per record: {shap_time_per_record:.6f} seconds")

print(f"Explanation overhead ratio: {overhead:.2f}x")

print("\nEvaluation completed!")

# Save evaluation results
results = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "Prediction Time",
        "SHAP Explanation Time",
        "Explanation Overhead Ratio"
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1,
        prediction_time,
        shap_time,
        overhead
    ]
})

results.to_csv(
    "results/explainability_evaluation.csv",
    index=False
)

print("Results saved in results folder.")
