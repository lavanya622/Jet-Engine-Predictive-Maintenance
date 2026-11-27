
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

# Load selected feature names
with open("models/feature_columns.txt", "r") as file:
    feature_columns = [
        line.strip()
        for line in file
        if line.strip()
    ]

# Reset previous stream data
requests.post(
    "http://127.0.0.1:8000/stream/reset/5"
)

# Send 35 sensor readings one by one
for _, row in engine_df.head(35).iterrows():

    reading = {
        feature: float(row[feature])
        for feature in feature_columns
    }

    payload = {
        "engine_id": 5,
        "reading": reading
    }

    response = requests.post(
        "http://127.0.0.1:8000/stream/predict",
        json=payload
    )

    print(
        "Cycle:", int(row["cycle"]),
        "| Status:", response.status_code,
        "| Response:", response.json()
    )
