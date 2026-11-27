
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# Project folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs/processed", exist_ok=True)

# Load RUL dataset
df = pd.read_csv("outputs/processed/train_with_rul.csv")

# Sensor and operating setting features
feature_columns = [
    col for col in df.columns
    if col.startswith("setting_") or col.startswith("sensor_")
]

# Split by engine ID BEFORE fitting the scaler
engine_ids = df["unit_id"].unique()

train_engines, val_engines = train_test_split(
    engine_ids,
    test_size=0.2,
    random_state=42
)

train_df = df[df["unit_id"].isin(train_engines)].copy()

# Identify constant features using TRAINING engines only
constant_features = [
    col for col in feature_columns
    if train_df[col].nunique() <= 1
]

selected_features = [
    col for col in feature_columns
    if col not in constant_features
]

print("Training engines:", len(train_engines))
print("Validation engines:", len(val_engines))
print("Constant features removed:", constant_features)
print("Selected features:", len(selected_features))

# Fit scaler ONLY on training engines
scaler = StandardScaler()
scaler.fit(train_df[selected_features])

# Transform all rows using the training-fitted scaler
df[selected_features] = scaler.transform(df[selected_features])

# Save processed data and scaler
df.to_csv(
    "outputs/processed/train_preprocessed.csv",
    index=False
)

joblib.dump(scaler, "models/scaler.pkl")

with open("models/feature_columns.txt", "w") as f:
    for col in selected_features:
        f.write(col + "\n")

print("\nPreprocessing completed successfully!")
print("Scaler fitted only on training engines.")
print("Processed data saved.")
