
import pandas as pd
import requests

# Load NASA test dataset
columns = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

test_df = pd.read_csv(
    "data/raw/test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Select Engine 5
engine_df = test_df[
    test_df["unit_id"] == 5
].sort_values("cycle")

# Read selected feature names
with open("models/feature_columns.txt", "r") as file:
    feature_columns = [
        line.strip()
        for line in file
        if line.strip()
    ]

# Select latest 30 readings
sequence_df = engine_df.tail(30)

# Prepare JSON request
sequence = sequence_df[feature_columns].to_dict(
    orient="records"
)

payload = {
    "sequence": sequence
}

# Send request to FastAPI
response = requests.post(
    "http://127.0.0.1:8000/predict",
    json=payload
)

print("HTTP Status:", response.status_code)
print("API Response:")
print(response.text)
