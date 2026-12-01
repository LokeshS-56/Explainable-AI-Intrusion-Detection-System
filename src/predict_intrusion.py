import pandas as pd
import joblib
import shap

# Load the trained model
model = joblib.load("models/random_forest_model.pkl")

# Load test data
X_test = pd.read_csv("dataset/CICIDS2017/X_test.csv")
y_test = pd.read_csv("dataset/CICIDS2017/y_test.csv").values.ravel()

# Select one network traffic record
sample = X_test.iloc[[2]]

# Predict network traffic
prediction = model.predict(sample)[0]

actual_label = y_test[2]

print("Model Prediction:", prediction)
print("Actual Dataset Label:", actual_label)

print("\n===== INTRUSION DETECTION SYSTEM =====")

if prediction == 0:
    print("Prediction: BENIGN (Normal Traffic)")
else:
    print("Prediction: MALICIOUS (Possible Attack)")

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Explain this prediction
shap_values = explainer.shap_values(sample)

print("\nSHAP explanation generated successfully!")
print("\nNetwork traffic features:")
print(sample)

print("\n=====================================")