import pandas as pd
import numpy as np

# Dataset path
file_path = "../dataset/CICIDS2017/Wednesday-workingHours.pcap_ISCX.csv"

print("Loading dataset...")
df = pd.read_csv(file_path)

print("Original shape:", df.shape)

# Remove leading/trailing spaces from column names
df.columns = df.columns.str.strip()

# Replace infinity values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Remove rows containing missing values
df.dropna(inplace=True)

# Convert labels:
# BENIGN = 0
# Everything else = 1 (attack)
df["Label"] = df["Label"].apply(
    lambda x: 0 if x == "BENIGN" else 1
)

print("Cleaned shape:", df.shape)

print("\nClass distribution:")
print(df["Label"].value_counts())

# Save cleaned dataset
output_path = "../dataset/CICIDS2017/cleaned_dataset.csv"
df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print(output_path)