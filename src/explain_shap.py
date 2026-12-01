
import os
import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

# Create results folder if it does not exist
os.makedirs("results", exist_ok=True)

# Load trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

# Load test dataset
X_test = pd.read_csv("dataset/CICIDS2017/X_test.csv")

# Select sample records
X_sample = X_test.head(100)

print("Generating SHAP explanations...")

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer.shap_values(X_sample)

# Select attack class (assuming label 1 = attack)
classes = list(model.classes_)
attack_index = classes.index(1) if 1 in classes else len(classes) - 1

if isinstance(shap_values, list):
    attack_shap = shap_values[attack_index]
elif getattr(shap_values, "ndim", 0) == 3:
    attack_shap = shap_values[:, :, attack_index]
else:
    attack_shap = shap_values

print("SHAP explanations generated!")

# --------------------------------
# 1. Feature Importance
# --------------------------------

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X_sample.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

# --------------------------------
# 2. SHAP Summary Plot
# --------------------------------

print("\nGenerating SHAP Summary Plot...")

shap.summary_plot(
    attack_shap,
    X_sample,
    show=False
)

plt.tight_layout()
plt.savefig(
    "results/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# --------------------------------
# 3. SHAP Global Bar Plot
# --------------------------------

print("\nGenerating SHAP Global Bar Plot...")

shap.summary_plot(
    attack_shap,
    X_sample,
    plot_type="bar",
    show=False
)

plt.tight_layout()
plt.savefig(
    "results/shap_global_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nBoth SHAP graphs saved successfully!")
print("Check the results folder.")
