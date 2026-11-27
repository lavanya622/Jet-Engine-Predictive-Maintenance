
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "outputs" / "processed" / "train_preprocessed.csv"

RF_FILE = BASE_DIR / "models" / "random_forest_model.pkl"

LSTM_FILE = BASE_DIR / "models" / "lstm_model.pth"

FEATURE_FILE = BASE_DIR / "models" / "feature_columns.txt"

OUTPUT_DIR = BASE_DIR / "outputs" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. DEVICE
# --------------------------------------------------

device = torch.device("cpu")


# --------------------------------------------------
# 3. LSTM ARCHITECTURE
# Must match train_lstm.py
# --------------------------------------------------

class LSTMRegressor(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(64, 1)

    def forward(self, x):

        output, _ = self.lstm(x)

        last_output = output[:, -1, :]

        return self.fc(last_output).squeeze(1)


# --------------------------------------------------
# 4. LOAD DATA
# --------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(DATA_FILE)

with open(FEATURE_FILE, "r") as file:

    features = [
        line.strip()
        for line in file
        if line.strip()
    ]

target = "RUL_capped"

required_columns = (
    ["unit_id", "cycle", target] + features
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )

df = df.sort_values(
    ["unit_id", "cycle"]
).reset_index(drop=True)

print("Dataset loaded successfully!")
print("Total rows:", len(df))
print("Number of engines:", df["unit_id"].nunique())
print("Number of features:", len(features))


# --------------------------------------------------
# 5. LOAD TRAINED MODELS
# --------------------------------------------------

print("\nLoading trained models...")

rf_model = joblib.load(RF_FILE)

checkpoint = torch.load(
    LSTM_FILE,
    map_location=device,
    weights_only=True
)

sequence_length = checkpoint["sequence_length"]

lstm_model = LSTMRegressor(
    input_size=len(features)
)

lstm_model.load_state_dict(
    checkpoint["model_state_dict"]
)

lstm_model.to(device)

lstm_model.eval()

print("Random Forest loaded!")
print("LSTM loaded!")
print("LSTM sequence length:", sequence_length)


# --------------------------------------------------
# 6. TRAIN / VALIDATION ENGINE SPLIT
# Same split as train.py and train_lstm.py
# --------------------------------------------------

engine_ids = df["unit_id"].unique()

train_engines, val_engines = train_test_split(
    engine_ids,
    test_size=0.2,
    random_state=42
)

val_df = df[
    df["unit_id"].isin(val_engines)
].copy()

val_df = val_df.sort_values(
    ["unit_id", "cycle"]
).reset_index(drop=True)

print("\nValidation engines:", len(val_engines))
print("Validation rows:", len(val_df))


# --------------------------------------------------
# 7. RANDOM FOREST PREDICTIONS
# --------------------------------------------------

print("\nGenerating Random Forest predictions...")

X_val = val_df[features]

rf_predictions = rf_model.predict(X_val)

rf_predictions = np.clip(
    rf_predictions,
    0,
    125
)


# --------------------------------------------------
# 8. LSTM SEQUENCE CREATION
# --------------------------------------------------

print("\nGenerating LSTM sequences...")

X_lstm = []
y_lstm = []
engine_list = []
cycle_list = []

for engine_id in val_engines:

    engine_data = val_df[
        val_df["unit_id"] == engine_id
    ].sort_values("cycle")

    sensor_values = engine_data[
        features
    ].values.astype(np.float32)

    rul_values = engine_data[
        target
    ].values.astype(np.float32)

    cycles = engine_data["cycle"].values

    if len(sensor_values) < sequence_length:

        continue

    for i in range(
        sequence_length - 1,
        len(sensor_values)
    ):

        sequence = sensor_values[
            i - sequence_length + 1 : i + 1
        ]

        X_lstm.append(sequence)

        y_lstm.append(rul_values[i])

        engine_list.append(engine_id)

        cycle_list.append(cycles[i])


X_lstm = np.array(
    X_lstm,
    dtype=np.float32
)

y_lstm = np.array(
    y_lstm,
    dtype=np.float32
)

print("LSTM sequence shape:", X_lstm.shape)

if len(X_lstm) == 0:

    raise ValueError(
        "No LSTM sequences generated. "
        "Check sequence length and validation data."
    )


# --------------------------------------------------
# 9. LSTM PREDICTIONS
# --------------------------------------------------

print("\nGenerating LSTM predictions...")

X_tensor = torch.tensor(
    X_lstm,
    dtype=torch.float32,
    device=device
)

with torch.no_grad():

    lstm_predictions = lstm_model(
        X_tensor
    ).cpu().numpy()

lstm_predictions = np.clip(
    lstm_predictions,
    0,
    125
)


# --------------------------------------------------
# 10. MATCH RANDOM FOREST PREDICTIONS
# Match the exact same rows and order as LSTM
# --------------------------------------------------

print("\nMatching Random Forest and LSTM validation rows...")

lstm_index = pd.DataFrame({
    "unit_id": engine_list,
    "cycle": cycle_list
})

# Start from lstm_index so the row order matches
# y_lstm and lstm_predictions exactly.

rf_match = lstm_index.merge(
    val_df,
    on=["unit_id", "cycle"],
    how="left",
    sort=False
)

if rf_match[features].isnull().any().any():

    raise ValueError(
        "Some LSTM validation rows could not be matched "
        "with Random Forest data."
    )

X_rf_matched = rf_match[features]

rf_matched_predictions = rf_model.predict(
    X_rf_matched
)

rf_matched_predictions = np.clip(
    rf_matched_predictions,
    0,
    125
)

actual_values = y_lstm

print("Matched validation samples:", len(actual_values))


# --------------------------------------------------
# 11. EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    return mae, rmse, r2


# --------------------------------------------------
# 12. NASA ASYMMETRIC SCORE
# --------------------------------------------------

def calculate_nasa_score(actual, predicted):

    actual = np.asarray(actual, dtype=np.float64)

    predicted = np.asarray(predicted, dtype=np.float64)

    errors = predicted - actual

    # Negative error:
    # Predicted RUL is lower than actual RUL.
    # This is an early prediction.

    # Positive error:
    # Predicted RUL is higher than actual RUL.
    # This is a late prediction.

    penalties = np.where(
        errors < 0,
        np.expm1(-errors / 13),
        np.expm1(errors / 10)
    )

    nasa_score = np.sum(penalties)

    early_rate = np.mean(errors < 0) * 100

    late_rate = np.mean(errors > 0) * 100

    exact_rate = np.mean(errors == 0) * 100

    return (
        nasa_score,
        early_rate,
        late_rate,
        exact_rate
    )


# --------------------------------------------------
# 13. CALCULATE ALL MODEL METRICS
# --------------------------------------------------

# Random Forest metrics

rf_mae, rf_rmse, rf_r2 = calculate_metrics(
    actual_values,
    rf_matched_predictions
)

rf_nasa, rf_early, rf_late, rf_exact = calculate_nasa_score(
    actual_values,
    rf_matched_predictions
)


# LSTM metrics

lstm_mae, lstm_rmse, lstm_r2 = calculate_metrics(
    actual_values,
    lstm_predictions
)

lstm_nasa, lstm_early, lstm_late, lstm_exact = calculate_nasa_score(
    actual_values,
    lstm_predictions
)


# --------------------------------------------------
# 14. PRINT RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)

print("MODEL EVALUATION RESULTS")

print("=" * 60)


print("\nRandom Forest:")

print(f"MAE        : {rf_mae:.4f}")

print(f"RMSE       : {rf_rmse:.4f}")

print(f"R2         : {rf_r2:.4f}")

print(f"NASA Score : {rf_nasa:.4f}")

print(f"Early Rate : {rf_early:.2f}%")

print(f"Late Rate  : {rf_late:.2f}%")

print(f"Exact Rate : {rf_exact:.2f}%")


print("\nLSTM:")

print(f"MAE        : {lstm_mae:.4f}")

print(f"RMSE       : {lstm_rmse:.4f}")

print(f"R2         : {lstm_r2:.4f}")

print(f"NASA Score : {lstm_nasa:.4f}")

print(f"Early Rate : {lstm_early:.2f}%")

print(f"Late Rate  : {lstm_late:.2f}%")

print(f"Exact Rate : {lstm_exact:.2f}%")


print("\n" + "=" * 60)


# --------------------------------------------------
# 15. SAVE MODEL COMPARISON CSV
# --------------------------------------------------

comparison_df = pd.DataFrame({

    "Model": [
        "Random Forest",
        "LSTM"
    ],

    "MAE": [
        rf_mae,
        lstm_mae
    ],

    "RMSE": [
        rf_rmse,
        lstm_rmse
    ],

    "R2": [
        rf_r2,
        lstm_r2
    ],

    "NASA_Score": [
        rf_nasa,
        lstm_nasa
    ],

    "Early_Prediction_Rate_Percent": [
        rf_early,
        lstm_early
    ],

    "Late_Prediction_Rate_Percent": [
        rf_late,
        lstm_late
    ],

    "Exact_Prediction_Rate_Percent": [
        rf_exact,
        lstm_exact
    ]

})

comparison_path = (
    OUTPUT_DIR / "model_comparison.csv"
)

comparison_df.to_csv(
    comparison_path,
    index=False
)

print("\nModel comparison CSV saved!")


# --------------------------------------------------
# 16. SAVE PREDICTIONS CSV
# --------------------------------------------------

predictions_df = pd.DataFrame({

    "Engine_ID": engine_list,

    "Cycle": cycle_list,

    "Actual_RUL": actual_values,

    "Random_Forest_Prediction": rf_matched_predictions,

    "LSTM_Prediction": lstm_predictions

})

predictions_path = (
    OUTPUT_DIR / "predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

print("Predictions CSV saved!")


# --------------------------------------------------
# 17. CREATE MAE COMPARISON GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["MAE"]
)

plt.title(
    "Random Forest vs LSTM - MAE Comparison"
)

plt.xlabel("Machine Learning Model")

plt.ylabel("Mean Absolute Error")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mae_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 18. CREATE RMSE COMPARISON GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["RMSE"]
)

plt.title(
    "Random Forest vs LSTM - RMSE Comparison"
)

plt.xlabel("Machine Learning Model")

plt.ylabel("Root Mean Squared Error")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "rmse_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 19. CREATE NASA SCORE COMPARISON GRAPH
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    comparison_df["Model"],
    comparison_df["NASA_Score"]
)

plt.title(
    "Random Forest vs LSTM - NASA Score Comparison"
)

plt.xlabel("Machine Learning Model")

plt.ylabel("NASA Asymmetric Score")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "nasa_score_comparison.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 20. FINAL RESULT
# --------------------------------------------------

print("\nEvaluation completed successfully!")

print("\nSaved files:")

print(comparison_path)

print(predictions_path)

print(OUTPUT_DIR / "mae_comparison.png")

print(OUTPUT_DIR / "rmse_comparison.png")

print(OUTPUT_DIR / "nasa_score_comparison.png")


if rf_mae < lstm_mae:

    print("\nBetter model based on MAE: Random Forest")

else:

    print("\nBetter model based on MAE: LSTM")


if rf_nasa < lstm_nasa:

    print("Better model based on NASA Score: Random Forest")

else:

    print("Better model based on NASA Score: LSTM")


print("\nAll evaluation results saved successfully!")
