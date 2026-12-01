import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load test data
X_test = pd.read_csv(
    "dataset/CICIDS2017/X_test.csv"
)

y_test = pd.read_csv(
    "dataset/CICIDS2017/y_test.csv"
).squeeze()

# Load trained model
model = joblib.load(
    "models/random_forest_model.pkl"
)

# Predict test labels
y_pred = model.predict(X_test)

# Evaluate model
print("\n===== MODEL EVALUATION =====")

print("Accuracy:", accuracy_score(y_test, y_pred))
print(
    "Precision:",
    precision_score(y_test, y_pred, zero_division=0)
)
print(
    "Recall:",
    recall_score(y_test, y_pred, zero_division=0)
)
print(
    "F1-score:",
    f1_score(y_test, y_pred, zero_division=0)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))