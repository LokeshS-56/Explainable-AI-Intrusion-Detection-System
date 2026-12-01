
import os
import joblib
import pandas as pd
import numpy as np

# Create results folder
os.makedirs("results", exist_ok=True)

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Load test data
X_test = pd.read_csv("dataset/CICIDS2017/X_test.csv")

# Select 100 records
X_sample = X_test.head(100)

print("Calculating confidence and uncertainty...")

# Get prediction probabilities
probabilities = model.predict_proba(X_sample)

# Get predicted classes
predictions = model.predict(X_sample)

# Calculate confidence
confidence = np.max(probabilities, axis=1) * 100

# Calculate normalized entropy-based uncertainty
n_classes = probabilities.shape[1]

if n_classes > 1:
    safe_probs = np.clip(probabilities, 1e-12, 1.0)
    entropy = -np.sum(
        safe_probs * np.log(safe_probs), axis=1
    )
    uncertainty = (
        entropy / np.log(n_classes)
    ) * 100
else:
    uncertainty = np.zeros(len(X_sample))

# Convert predictions to readable labels
classes = list(model.classes_)

def get_label(prediction):
    if prediction == 0:
        return "BENIGN"
    elif prediction == 1:
        return "ATTACK"
    return str(prediction)

# Create results
results = pd.DataFrame({
    "Prediction": [
        get_label(p) for p in predictions
    ],
    "Confidence (%)": confidence,
    "Uncertainty (%)": uncertainty
})

# Display results
print("\n===== IDS CONFIDENCE REPORT =====")
print(results.head(10).to_string(index=False))

# Save results
results.to_csv(
    "results/confidence_report.csv",
    index=False
)

print("\nConfidence estimation completed!")
print("Report saved in results/confidence_report.csv")
