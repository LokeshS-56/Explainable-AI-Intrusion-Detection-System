import pandas as pd

file_path = "../dataset/CICIDS2017/Wednesday-workingHours.pcap_ISCX.csv"

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nAttack labels:")
print(df[" Label"].value_counts())