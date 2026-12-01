import streamlit as st
import pandas as pd
import joblib
import os
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="AI Intrusion Detection System",
    page_icon="🛡️",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("models/random_forest_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("dataset/CICIDS2017/X_test.csv")

model = load_model()
X_test = load_data()

st.title("🛡️ Explainable AI-Based Intrusion Detection System")

st.write(
    "Detect suspicious network traffic using Machine Learning "
    "and understand predictions using Explainable AI."
)

st.sidebar.header("Project Details")
st.sidebar.write("Algorithm: Random Forest")
st.sidebar.write("Explainability: SHAP")
st.sidebar.write("Dataset: CIC-IDS2017")

col1, col2 = st.columns(2)

col1.metric("Test Records", f"{len(X_test):,}")
col2.metric("Network Features", len(X_test.columns))

st.subheader("Network Traffic Dataset")
st.dataframe(X_test.head(10), use_container_width=True)

st.divider()

st.subheader("Intrusion Detection")

record_number = st.number_input(
    "Select a network traffic record",
    min_value=0,
    max_value=len(X_test) - 1,
    value=0,
    step=1
)


if st.button("Analyze Traffic"):

    sample = X_test.iloc[[int(record_number)]]

    prediction = model.predict(sample)[0]

    # Identify the predicted class
    classes = list(model.classes_)
    class_index = classes.index(prediction)

    st.subheader("Prediction Result")

    if prediction == 0:
        st.success("BENIGN — Normal Traffic")
    else:
        st.error("MALICIOUS — Possible Attack")

    st.subheader("Why did the model make this prediction?")

    with st.spinner("Generating SHAP explanation..."):

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)

        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            values = shap_values[class_index][0]

        else:
            if hasattr(shap_values, "values"):
                shap_values = shap_values.values

            if shap_values.ndim == 3:
                values = shap_values[0, :, class_index]

            elif shap_values.ndim == 2:
                values = shap_values[0]

            else:
                raise ValueError("Unexpected SHAP output format")

        # Create explanation dataframe
        explanation = pd.DataFrame({
            "Feature": sample.columns,
            "SHAP Value": values
        })

        explanation["Absolute Impact"] = (
            explanation["SHAP Value"].abs()
        )

        explanation["Contribution"] = explanation[
            "SHAP Value"
        ].apply(
            lambda x: "Supports prediction"
            if x > 0 else "Opposes prediction"
        )

        explanation = explanation.sort_values(
            "Absolute Impact",
            ascending=False
        ).head(10)

        st.write("### Top 10 Important Features")

        st.dataframe(
            explanation,
            use_container_width=True
        )

        # Local SHAP visualization
        st.write("### Individual Prediction Explanation")

        fig, ax = plt.subplots(figsize=(10, 5))

        plot_data = explanation.sort_values("SHAP Value")

        ax.barh(
            plot_data["Feature"],
            plot_data["SHAP Value"]
        )

        ax.axvline(0, linestyle="--")

        ax.set_xlabel("SHAP Value")
        ax.set_ylabel("Network Features")
        ax.set_title("Why This Traffic Was Classified")

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    st.write("### Selected Network Traffic Features")

    st.dataframe(
        sample,
        use_container_width=True
    )

st.divider()

st.subheader("SHAP Feature Importance")

image_path = "results/shap_summary.png"

if os.path.exists(image_path):
    st.image(
        image_path,
        caption="SHAP Summary Plot",
        use_container_width=True
    )
else:
    st.info("SHAP visualization is not available yet.")

st.caption(
    "Academic demonstration only. Predictions are based on the "
    "trained model and are not proof of a real-world attack."
)