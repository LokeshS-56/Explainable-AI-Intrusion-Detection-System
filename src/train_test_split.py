import pandas as pd
from sklearn.model_selection import train_test_split

# Load cleaned dataset
file_path ="dataset/CICIDS2017/cleaned_dataset.csv"

df = pd.read_csv(file_path)

print("Cleaned dataset loaded successfully!")
print("Shape:", df.shape)

# Separate features and target
X = df.drop("Label", axis=1)
y = df["Label"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nData split completed!")
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# Save split datasets
X_train.to_csv("../dataset/CICIDS2017/X_train.csv", index=False)
X_test.to_csv("../dataset/CICIDS2017/X_test.csv", index=False)
y_train.to_csv("../dataset/CICIDS2017/y_train.csv", index=False)
y_test.to_csv("../dataset/CICIDS2017/y_test.csv", index=False)

print("\nTrain and test datasets saved successfully!")