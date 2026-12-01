import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Load training and testing data
X_train = pd.read_csv("dataset/CICIDS2017/X_train.csv")
X_test = pd.read_csv("dataset/CICIDS2017/X_test.csv")
y_train = pd.read_csv("dataset/CICIDS2017/y_train.csv").values.ravel()
y_test = pd.read_csv("dataset/CICIDS2017/y_test.csv").values.ravel()

# Create the Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

# Train the model
print("Training Random Forest model...")
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Training Completed!")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save the trained model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/random_forest_model.pkl")

print("\nModel saved successfully!")