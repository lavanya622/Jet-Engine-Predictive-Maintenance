
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

print("===== RANDOM FOREST MODEL TRAINING =====")

# Load preprocessed dataset
data_path = Path("outputs/processed/train_preprocessed.csv")

if not data_path.exists():
    raise FileNotFoundError(
        "Preprocessed data not found. Run preprocessing.py first."
    )

df = pd.read_csv(data_path)

# Load feature names
with open("models/feature_columns.txt", "r") as file:
    features = file.read().splitlines()

# Input features and target
X = df[features]
y = df["RUL_capped"]

print("\nInput Features Shape:", X.shape)
print("Target Shape:", y.shape)

# Split data by engine ID to avoid mixing the same engine
engine_ids = df["unit_id"].unique()

train_ids, val_ids = train_test_split(
    engine_ids,
    test_size=0.2,
    random_state=42
)

train_mask = df["unit_id"].isin(train_ids)
val_mask = df["unit_id"].isin(val_ids)

X_train = X.loc[train_mask]
X_val = X.loc[val_mask]

y_train = y.loc[train_mask]
y_val = y.loc[val_mask]

print("\nTraining Rows:", len(X_train))
print("Validation Rows:", len(X_val))

# Build Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

# Train model
print("\nTraining Started...")
model.fit(X_train, y_train)

# Predict RUL
predictions = model.predict(X_val)

# Evaluate model
mae = mean_absolute_error(y_val, predictions)
rmse = np.sqrt(mean_squared_error(y_val, predictions))

print("\n===== MODEL PERFORMANCE =====")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

# Save model
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/random_forest_model.pkl")

print("\nModel saved successfully!")
print("Random Forest Training Completed!")