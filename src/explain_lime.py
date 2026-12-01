
import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

os.makedirs("results", exist_ok=True)

# Load model and datasets
model = joblib.load("models/random_forest_model.pkl")

X_train = pd.read_csv("dataset/CICIDS2017/X_train.csv")
X_test = pd.read_csv("dataset/CICIDS2017/X_test.csv")

# Create LIME explainer
explainer = LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=X_train.columns.tolist(),
    class_names=["BENIGN", "ATTACK"],
    mode="classification",
    discretize_continuous=True,
    random_state=42
)

# Select one test record
record = X_test.iloc[0].values

print("Generating LIME explanation...")

# Generate explanation
prediction = model.predict(record.reshape(1, -1))[0]

exp = explainer.explain_instance(
    record,
    model.predict_proba,
    num_features=10,
    num_samples=5000
)

# Display prediction
print("Prediction:", prediction)

print("\nTop contributing features:")
print(exp.as_list())

# Save explanation as HTML
exp.save_to_file("results/lime_explanation.html")

# Save graph
fig = exp.as_pyplot_figure()
fig.tight_layout()
fig.savefig(
    "results/lime_explanation.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

print("\nLIME explanation generated successfully!")
