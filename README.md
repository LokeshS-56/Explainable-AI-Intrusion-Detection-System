# Explainable AI-Based Intrusion Detection System (XAI-IDS)

## Project Overview
The **Explainable AI-Based Intrusion Detection System (XAI-IDS)** is a machine-learning-based project that classifies network traffic as **Benign** or **Malicious** using the CIC-IDS2017 dataset. It combines intrusion detection with explainability techniques to help users understand which features contributed to a model's prediction.

The project uses a trained Random Forest model for traffic classification and SHAP (SHapley Additive exPlanations) to explain model predictions. A Streamlit dashboard provides an interactive interface to inspect test records and their predictions.

> **Scope:** This project currently analyzes dataset-based network-flow records. It does not capture or monitor live network traffic.

## Problem Statement
Traditional intrusion detection systems can flag suspicious traffic without making their decisions easy for users to understand. Machine-learning models can also be difficult to interpret.

This project aims to classify network traffic and provide explanations of the features that influence the model's predictions, improving transparency and interpretability.

## Objectives
- Collect and preprocess the CIC-IDS2017 dataset.
- Prepare network-flow features for machine-learning training and testing.
- Train machine-learning models for traffic classification.
- Evaluate classification performance using metrics such as accuracy, precision, recall, F1-score and confusion matrix.
- Compare multiple machine-learning algorithms.
- Identify important features that influence predictions.
- Use SHAP to explain individual predictions and overall model behaviour.
- Present predictions and explanations through an interactive Streamlit dashboard.

## System Architecture

```mermaid
flowchart TD
    A[CIC-IDS2017 Dataset] --> B[Data Cleaning and Preprocessing]
    B --> C[Train-Test Split]
    C --> D[Model Training and Comparison]
    D --> E[Trained Random Forest Model]
    C --> F[Test Records]
    E --> G[Traffic Classification]
    F --> G
    G --> H[Benign or Malicious Prediction]
    E --> I[SHAP Explainability]
    F --> I
    H --> J[Streamlit Dashboard]
    I --> J
    J --> K[Prediction and Explanations]
```

## Technologies Used
| Technology | Purpose |
|---|---|
| Python | Project programming language |
| Pandas | Data handling and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine-learning algorithms and evaluation |
| XGBoost | Additional model comparison, when installed |
| SHAP | Explainability of machine-learning predictions |
| Matplotlib | Plot generation |
| Streamlit | Interactive dashboard |
| Joblib / Pickle | Saving and loading trained models |

## Dataset
- **Dataset:** CIC-IDS2017
- **Purpose:** Used to train, test and evaluate the intrusion-detection models.
- **Input:** Processed network-flow features.
- **Output classes:** Benign and Malicious.

The dataset and generated CSV files are not included in this repository because of their size. The dashboard and scripts that load the dataset require the appropriate processed files to be available locally.

## Methodology
1. **Data preparation:** Load and clean the CIC-IDS2017 data.
2. **Preprocessing:** Prepare the feature data and target labels.
3. **Train-test split:** Separate the data into training and testing sets.
4. **Model training:** Train classification algorithms, including Random Forest, and compare selected models.
5. **Evaluation:** Evaluate the trained models using classification metrics and confusion matrices.
6. **Prediction:** Classify selected test records as Benign or Malicious.
7. **Explainability:** Use SHAP to examine overall feature importance and explain individual model predictions.
8. **Dashboard:** Display test data, predictions and explanations through Streamlit.

## Machine-Learning Models
The project includes model comparison involving:
- Decision Tree
- Random Forest
- Logistic Regression
- XGBoost (if installed and available in the comparison script)

The saved Random Forest model is used by the dashboard for classification.

## Explainability with SHAP
SHAP is used to understand the contribution of features to the model's predictions.

- **Global explanation:** SHAP summary plot highlights features that influence predictions across a sample of records.
- **Local explanation:** The dashboard displays feature-level contributions for an individual analyzed record.

SHAP explanations describe the trained model's behaviour; they do not by themselves establish that a prediction is correct or that a feature is causal.

## Results
The Random Forest model was evaluated on the prepared test set. The project includes evaluation scripts and a model-comparison output.

Reported test accuracy during development was approximately **99.96%**. This result applies to the prepared dataset split and should not be interpreted as proof of performance on live network traffic or unseen environments.

Evaluation and comparison scripts:
- `src/evaluate_model.py`
- `src/compare_models.py`

The model-comparison CSV is generated under `results/` when the comparison script is run.

## Streamlit Dashboard
The dashboard allows users to:
- View project and model information.
- Inspect test-record data.
- Select a test record for analysis.
- View the Benign or Malicious prediction.
- View the SHAP summary plot.
- Inspect feature-level SHAP contributions for an individual prediction.

## Project Structure
```text
Explainable-AI-Based-Intrusion-Detection-System/
├── app/
│   └── main.py
├── src/
│   ├── train_test_split.py
│   ├── train_random_forest.py
│   ├── explain_shap.py
│   ├── predict_intrusion.py
│   ├── evaluate_model.py
│   └── compare_models.py
├── models/
│   └── random_forest_model.pkl
├── results/
│   └── shap_summary.png
├── dataset/
│   └── CICIDS2017/          # Local dataset files; not committed
├── requirements.txt           # Add/maintain dependencies here
└── README.md
```

> The structure above describes the main files used in the project. Some generated files and local dataset files may not be present in the repository.

## Installation and Execution

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Create a virtual environment
```bash
python -m venv venv
```

### 3. Activate the environment (Windows PowerShell)
```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies
If a `requirements.txt` is available:
```bash
pip install -r requirements.txt
```

Alternatively, install the main packages:
```bash
pip install streamlit pandas numpy scikit-learn matplotlib shap joblib xgboost
```

### 5. Prepare the dataset
Place the CIC-IDS2017 dataset and the processed/split files in the locations expected by the project scripts under `dataset/CICIDS2017/`.

The dashboard currently loads the trained model and test data from the project's expected local paths. Ensure those files are available before launching it.

### 6. Run the dashboard
```bash
python -m streamlit run app/main.py
```

Streamlit will provide a local URL in the terminal, usually:
```text
http://localhost:8501
```

## Limitations
- The current implementation analyzes prepared dataset records rather than capturing live network traffic.
- Performance on the prepared test set may not generalize to other networks, traffic distributions or unseen attacks.
- The dataset and processed CSV files are not included in the repository.
- SHAP explanations indicate model feature contributions; they do not guarantee correctness or causation.

## Future Scope
- Integrate live traffic capture and flow-feature extraction.
- Test the model on additional datasets and real-world network environments.
- Investigate detection of previously unseen and adversarial attacks.
- Add uncertainty estimates to predictions.
- Evaluate explanation stability, fidelity and computational overhead.
- Improve the dashboard for operational use by security analysts.

## Disclaimer
This project is developed for academic and educational purposes. It is not a production-ready security monitoring system and should not be relied upon as the sole method of protecting a network.

## Author
Developed as an academic mini-project.
