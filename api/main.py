
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict


# -------------------------------------------------
# 1. Project paths
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "raw"

SCALER_PATH = MODEL_DIR / "scaler.pkl"
RF_PATH = MODEL_DIR / "random_forest_model.pkl"
LSTM_PATH = MODEL_DIR / "lstm_model.pth"
FEATURE_PATH = MODEL_DIR / "feature_columns.txt"

TEST_PATH = DATA_DIR / "test_FD001.txt"


# -------------------------------------------------
# 2. API initialization
# -------------------------------------------------

app = FastAPI(
    title="Jet Engine Predictive Maintenance API",
    description="Predict Remaining Useful Life (RUL) using Random Forest and LSTM.",
    version="1.0.0"
)


# -------------------------------------------------
# 3. LSTM architecture
# Must match the training architecture
# -------------------------------------------------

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
        return self.fc(last_output)


# -------------------------------------------------
# 4. Load trained models and preprocessing objects
# -------------------------------------------------

try:
    scaler = joblib.load(SCALER_PATH)
    rf_model = joblib.load(RF_PATH)

    with open(FEATURE_PATH, "r") as file:
        feature_columns = [
            line.strip()
            for line in file
            if line.strip()
        ]

    checkpoint = torch.load(
        LSTM_PATH,
        map_location="cpu",
        weights_only=True
    )

    lstm_model = LSTMRegressor(
        input_size=len(feature_columns)
    )

    lstm_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    lstm_model.eval()

    test_df = pd.read_csv(
        TEST_PATH,
        sep=r"\s+",
        header=None
    )

    test_df = test_df.iloc[:, :26]

    columns = (
        ["unit_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    test_df.columns = columns

    models_loaded = True

except Exception as error:
    models_loaded = False
    loading_error = str(error)


# -------------------------------------------------
# 5. Request format for prediction
# -------------------------------------------------

class PredictionRequest(BaseModel):
    sequence: List[Dict[str, float]]


# -------------------------------------------------
# 6. Health check endpoint
# -------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Jet Engine Predictive Maintenance API is running",
        "status": "success"
    }


@app.get("/health")
def health():

    if not models_loaded:
        raise HTTPException(
            status_code=500,
            detail=f"Model loading failed: {loading_error}"
        )

    return {
        "status": "healthy",
        "models": ["Random Forest", "LSTM"]
    }


# -------------------------------------------------
# 7. Prediction helper
# -------------------------------------------------

def make_prediction(sequence_df):

    if not models_loaded:
        raise HTTPException(
            status_code=500,
            detail=f"Models are not loaded: {loading_error}"
        )

    if len(sequence_df) < 30:
        raise HTTPException(
            status_code=400,
            detail="At least 30 sensor readings are required."
        )

    missing_features = [
        feature
        for feature in feature_columns
        if feature not in sequence_df.columns
    ]

    if missing_features:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {missing_features}"
        )

    # Keep only the latest 30 readings
    sequence_df = sequence_df.tail(30)

    # Arrange columns in training order
    raw_features = sequence_df[feature_columns]

    # Apply training-fitted scaler
    scaled_features = scaler.transform(raw_features)

    # Random Forest uses the latest reading
    rf_input = scaled_features[-1].reshape(1, -1)

    rf_prediction = float(
        rf_model.predict(rf_input)[0]
    )

    # LSTM uses all 30 readings
    lstm_input = torch.tensor(
        scaled_features,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():
        lstm_prediction = float(
            lstm_model(lstm_input).item()
        )

    # RUL values are capped between 0 and 125
    rf_prediction = float(
        np.clip(rf_prediction, 0, 125)
    )

    lstm_prediction = float(
        np.clip(lstm_prediction, 0, 125)
    )

    # Illustrative alert thresholds
    if lstm_prediction <= 20:
        risk = "HIGH"
    elif lstm_prediction <= 60:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "random_forest_rul": round(rf_prediction, 2),
        "lstm_rul": round(lstm_prediction, 2),
        "risk_level": risk,
        "unit": "cycles"
    }


# -------------------------------------------------
# 8. Prediction using submitted sensor readings
# -------------------------------------------------

@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        sequence_df = pd.DataFrame(request.sequence)

        result = make_prediction(sequence_df)

        return {
            "status": "success",
            "prediction": result
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# -------------------------------------------------
# 9. Demo prediction using NASA test dataset
# -------------------------------------------------

@app.get("/predict/test/{engine_id}")
def predict_test_engine(engine_id: int):

    if not models_loaded:
        raise HTTPException(
            status_code=500,
            detail=f"Models are not loaded: {loading_error}"
        )

    engine_df = test_df[
        test_df["unit_id"] == engine_id
    ].sort_values("cycle")

    if engine_df.empty:
        raise HTTPException(
            status_code=404,
            detail="Engine ID not found in test dataset."
        )

    if len(engine_df) < 30:
        raise HTTPException(
            status_code=400,
            detail="This engine has fewer than 30 readings."
        )

    result = make_prediction(engine_df)

    return {
        "status": "success",
        "engine_id": engine_id,
        "recorded_cycles": int(engine_df["cycle"].max()),
        "prediction": result
    }

# -------------------------------------------------
# 10. Streaming prediction API
# -------------------------------------------------

# Store recent sensor readings separately for each engine
stream_buffers = {}


@app.post("/stream/predict")
def stream_predict(request: dict):

    try:
        engine_id = request.get("engine_id")
        reading = request.get("reading")

        if engine_id is None or not isinstance(reading, dict):
            raise HTTPException(
                status_code=400,
                detail="Provide engine_id and reading."
            )

        missing_features = [
            feature
            for feature in feature_columns
            if feature not in reading
        ]

        if missing_features:
            raise HTTPException(
                status_code=400,
                detail=f"Missing features: {missing_features}"
            )

        # Create a buffer for this engine if needed
        if engine_id not in stream_buffers:
            stream_buffers[engine_id] = []

        # Keep only the selected model features
        sensor_reading = {
            feature: float(reading[feature])
            for feature in feature_columns
        }

        # Add the new sensor reading
        stream_buffers[engine_id].append(sensor_reading)

        # Keep only the latest 30 readings
        stream_buffers[engine_id] = (
            stream_buffers[engine_id][-30:]
        )

        current_count = len(stream_buffers[engine_id])

        # Wait until 30 readings are collected
        if current_count < 30:
            return {
                "status": "collecting",
                "engine_id": engine_id,
                "readings_received": current_count,
                "readings_required": 30,
                "remaining_readings": 30 - current_count
            }

        # Generate prediction using latest 30 readings
        sequence_df = pd.DataFrame(
            stream_buffers[engine_id]
        )

        result = make_prediction(sequence_df)

        return {
            "status": "success",
            "engine_id": engine_id,
            "readings_received": current_count,
            "prediction": result
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# -------------------------------------------------
# 11. Reset streaming buffer
# -------------------------------------------------

@app.post("/stream/reset/{engine_id}")
def reset_stream(engine_id: int):

    stream_buffers.pop(engine_id, None)

    return {
        "status": "success",
        "message": f"Streaming buffer reset for engine {engine_id}"
    }
