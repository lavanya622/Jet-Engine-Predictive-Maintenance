
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Jet Engine Predictive Maintenance",
    page_icon="✈️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
EVALUATION_DIR = BASE_DIR / "outputs" / "evaluation"

TEST_FILE = DATA_DIR / "test_FD001.txt"
RUL_FILE = DATA_DIR / "RUL_FD001.txt"

SCALER_FILE = MODEL_DIR / "scaler.pkl"
RF_FILE = MODEL_DIR / "random_forest_model.pkl"
LSTM_FILE = MODEL_DIR / "lstm_model.pth"
FEATURE_FILE = MODEL_DIR / "feature_columns.txt"

METRICS_FILE = EVALUATION_DIR / "model_comparison.csv"

# ==================================================
# 2. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background-color: #111c32;
}

h1, h2, h3 {
    color: #e2e8f0;
}

p, label {
    color: #cbd5e1;
}

div[data-testid="stMetric"] {
    background-color: #17243b;
    border: 1px solid #263852;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #38bdf8;
}

div[data-testid="stMetricLabel"] {
    color: #cbd5e1;
}

hr {
    border-color: #263852;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# 3. LSTM MODEL ARCHITECTURE
# ==================================================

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

# ==================================================
# 4. LOAD MODELS
# ==================================================

@st.cache_resource
def load_models():

    scaler = joblib.load(SCALER_FILE)

    rf_model = joblib.load(RF_FILE)

    with open(FEATURE_FILE, "r") as file:

        features = [
            line.strip()
            for line in file
            if line.strip()
        ]

    checkpoint = torch.load(
        LSTM_FILE,
        map_location="cpu",
        weights_only=True
    )

    sequence_length = checkpoint["sequence_length"]

    lstm_features = checkpoint["features"]

    # Verify feature order
    if list(features) != list(lstm_features):
        raise ValueError(
            "Feature order mismatch between feature_columns.txt "
            "and LSTM checkpoint."
        )

    lstm_model = LSTMRegressor(
        input_size=len(features)
    )

    lstm_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    lstm_model.eval()

    return (
        scaler,
        rf_model,
        lstm_model,
        features,
        sequence_length
    )

# ==================================================
# 5. LOAD TEST DATA AND ACTUAL RUL
# ==================================================

@st.cache_data
def load_test_data():

    columns = (
        ["unit_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    test_df = pd.read_csv(
        TEST_FILE,
        sep=r"\s+",
        header=None,
        names=columns
    )

    actual_rul = pd.read_csv(
        RUL_FILE,
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    actual_rul["unit_id"] = np.arange(
        1,
        len(actual_rul) + 1
    )

    return test_df, actual_rul

# ==================================================
# 6. LOAD EVALUATION METRICS
# ==================================================

@st.cache_data
def load_evaluation_metrics():

    if METRICS_FILE.exists():
        return pd.read_csv(METRICS_FILE)

    return None

# ==================================================
# 7. CHECK REQUIRED FILES
# ==================================================

st.title("✈️ Jet Engine Predictive Maintenance")

st.markdown(
    "### Remaining Useful Life (RUL) Prediction System"
)

st.caption(
    "NASA C-MAPSS FD001 Dataset | Random Forest + LSTM"
)

st.divider()

required_files = [
    TEST_FILE,
    RUL_FILE,
    SCALER_FILE,
    RF_FILE,
    LSTM_FILE,
    FEATURE_FILE
]

missing_files = [
    str(path)
    for path in required_files
    if not path.exists()
]

if missing_files:

    st.error("Required project files are missing:")

    for file in missing_files:
        st.write(f"- {file}")

    st.stop()

# ==================================================
# 8. LOAD ALL FILES
# ==================================================

try:

    (
        scaler,
        rf_model,
        lstm_model,
        features,
        sequence_length
    ) = load_models()

    test_df, actual_rul = load_test_data()

    metrics_df = load_evaluation_metrics()

except Exception as error:

    st.error(f"Error loading project files: {error}")

    st.stop()

# ==================================================
# 9. SIDEBAR
# ==================================================

st.sidebar.title("⚙️ Control Panel")

st.sidebar.markdown("### Engine Selection")

engine_ids = sorted(
    test_df["unit_id"].unique()
)

selected_engine = st.sidebar.selectbox(
    "Select Engine ID",
    engine_ids
)

st.sidebar.divider()

st.sidebar.markdown("### Project Information")

st.sidebar.write("Dataset: NASA C-MAPSS")
st.sidebar.write("Dataset: FD001")
st.sidebar.write("Models: Random Forest & LSTM")
st.sidebar.write("Task: RUL Prediction")

# ==================================================
# 10. SELECT TEST ENGINE
# ==================================================

engine_data = test_df[
    test_df["unit_id"] == selected_engine
].copy()

engine_data = engine_data.sort_values(
    "cycle"
).reset_index(drop=True)

latest_row = engine_data.iloc[-1]

latest_cycle = int(
    latest_row["cycle"]
)

total_cycles = len(engine_data)

# ==================================================
# 11. PREPROCESS TEST ENGINE DATA
# ==================================================

try:

    missing_features = [
        feature for feature in features
        if feature not in engine_data.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features in test data: {missing_features}"
        )

    # Preserve the exact training feature order
    raw_features = engine_data[features].astype(float)

    # Transform using training-fitted scaler
    sequence_scaled = scaler.transform(raw_features)

    # Random Forest prediction on latest cycle
    latest_scaled = sequence_scaled[-1].reshape(1, -1)

    rf_prediction = float(
        rf_model.predict(latest_scaled)[0]
    )

    # LSTM prediction
    if len(sequence_scaled) >= sequence_length:

        sequence = sequence_scaled[-sequence_length:]

        sequence_tensor = torch.tensor(
            sequence,
            dtype=torch.float32
        ).unsqueeze(0)

        with torch.no_grad():

            lstm_prediction = float(
                lstm_model(sequence_tensor).item()
            )

    else:

        lstm_prediction = np.nan

    rf_prediction = float(
        np.clip(rf_prediction, 0, 125)
    )

    if not np.isnan(lstm_prediction):

        lstm_prediction = float(
            np.clip(lstm_prediction, 0, 125)
        )

except Exception as error:

    st.error(f"Prediction error: {error}")

    st.stop()

# ==================================================
# 12. ACTUAL RUL
# ==================================================

actual_value = float(
    actual_rul.loc[
        actual_rul["unit_id"] == selected_engine,
        "RUL"
    ].iloc[0]
)

# ==================================================
# 13. ENGINE OVERVIEW
# ==================================================

st.subheader("📊 Engine Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Selected Engine",
        f"Engine {selected_engine}"
    )

with col2:

    st.metric(
        "Recorded Cycles",
        total_cycles
    )

with col3:

    st.metric(
        "Latest Cycle",
        latest_cycle
    )

with col4:

    st.metric(
        "Estimated RUL (LSTM)",
        (
            f"{lstm_prediction:.2f} cycles"
            if not np.isnan(lstm_prediction)
            else "Not available"
        )
    )

# ==================================================
# 14. ENGINE HEALTH STATUS
# ==================================================

st.divider()

st.subheader("🩺 Engine Health Status")

if np.isnan(lstm_prediction):

    st.warning(
        "Insufficient sequence data for LSTM prediction."
    )

elif lstm_prediction > 60:

    st.success(
        "LOW RISK: Estimated RUL is above 60 cycles."
    )

elif lstm_prediction > 20:

    st.warning(
        "MEDIUM RISK: Monitor this engine carefully."
    )

else:

    st.error(
        "HIGH RISK: Estimated remaining life is low."
    )

st.caption(
    "Risk thresholds are illustrative project thresholds, "
    "not validated engineering safety limits."
)

# ==================================================
# 15. SENSOR MONITORING
# ==================================================

st.divider()

st.subheader("📈 Sensor Monitoring")

sensor_columns = [
    feature for feature in features
    if feature.startswith("sensor_")
]

if sensor_columns:

    selected_sensor = st.selectbox(
        "Choose Sensor",
        sensor_columns
    )

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        engine_data["cycle"],
        engine_data[selected_sensor],
        linewidth=2
    )

    ax.set_title(
        f"{selected_sensor.replace('_', ' ').title()} Trend"
    )

    ax.set_xlabel("Operating Cycle")
    ax.set_ylabel("Raw Sensor Reading")

    ax.grid(alpha=0.3)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

else:

    st.warning("No sensor columns available.")

# ==================================================
# 16. MODEL PREDICTION COMPARISON
# ==================================================

st.divider()

st.subheader("🤖 Model Prediction Comparison")

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Random Forest Prediction",
        f"{rf_prediction:.2f} cycles"
    )

with col2:

    st.metric(
        "LSTM Prediction",
        (
            f"{lstm_prediction:.2f} cycles"
            if not np.isnan(lstm_prediction)
            else "Not available"
        )
    )

comparison_prediction = pd.DataFrame({

    "Model": [
        "Random Forest",
        "LSTM",
        "Actual RUL"
    ],

    "RUL": [
        rf_prediction,
        lstm_prediction,
        actual_value
    ]

})

fig, ax = plt.subplots(figsize=(9, 4))

ax.bar(
    comparison_prediction["Model"],
    comparison_prediction["RUL"]
)

ax.set_ylabel("Remaining Useful Life (Cycles)")
ax.set_title("Actual vs Predicted RUL")

ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

st.pyplot(fig)

plt.close(fig)

# ==================================================
# 17. MODEL PERFORMANCE EVALUATION
# ==================================================

st.divider()

st.subheader("🏆 Model Performance Evaluation")

if metrics_df is not None and not metrics_df.empty:

    metrics_df.columns = [
        str(column).strip()
        for column in metrics_df.columns
    ]

    # Exact column names from your CSV
    expected_columns = [
        "Model",
        "MAE",
        "RMSE",
        "R2",
        "NASA_Score",
        "Early_Prediction_Rate_Percent",
        "Late_Prediction_Rate_Percent",
        "Exact_Prediction_Rate_Percent"
    ]

    missing_columns = [
        column for column in expected_columns
        if column not in metrics_df.columns
    ]

    if missing_columns:

        st.warning(
            f"Missing evaluation columns: {missing_columns}"
        )

    else:

        # Convert metric columns to numeric
        numeric_columns = expected_columns[1:]

        for column in numeric_columns:

            metrics_df[column] = pd.to_numeric(
                metrics_df[column],
                errors="coerce"
            )

        # Display readable table
        display_metrics = metrics_df[
            expected_columns
        ].rename(
            columns={
                "Early_Prediction_Rate_Percent": "Early Rate (%)",
                "Late_Prediction_Rate_Percent": "Late Rate (%)",
                "Exact_Prediction_Rate_Percent": "Exact Rate (%)"
            }
        )

        st.markdown("### Validation Results")

        st.dataframe(
            display_metrics,
            use_container_width=True,
            hide_index=True
        )

        # Best models
        best_mae = metrics_df.loc[
            metrics_df["MAE"].idxmin()
        ]

        best_rmse = metrics_df.loc[
            metrics_df["RMSE"].idxmin()
        ]

        best_nasa = metrics_df.loc[
            metrics_df["NASA_Score"].idxmin()
        ]

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Best Model - MAE",
                str(best_mae["Model"])
            )

        with col2:

            st.metric(
                "Best Model - RMSE",
                str(best_rmse["Model"])
            )

        with col3:

            st.metric(
                "Best Model - NASA Score",
                str(best_nasa["Model"])
            )

        # MAE chart
        st.markdown("### MAE Comparison")

        st.bar_chart(
            metrics_df.set_index("Model")[["MAE"]]
        )

        # RMSE chart
        st.markdown("### RMSE Comparison")

        st.bar_chart(
            metrics_df.set_index("Model")[["RMSE"]]
        )

        # NASA score chart
        st.markdown("### NASA Asymmetric Score")

        st.bar_chart(
            metrics_df.set_index("Model")[["NASA_Score"]]
        )

        # Early vs Late prediction rates
        st.markdown("### Early vs Late Prediction Rate")

        rate_data = metrics_df.set_index("Model")[
            [
                "Early_Prediction_Rate_Percent",
                "Late_Prediction_Rate_Percent"
            ]
        ].rename(
            columns={
                "Early_Prediction_Rate_Percent": "Early Rate (%)",
                "Late_Prediction_Rate_Percent": "Late Rate (%)"
            }
        )

        st.bar_chart(rate_data)

        st.success(
            f"Best model based on NASA Score: {best_nasa['Model']}"
        )

else:

    st.warning(
        "Model comparison file not found."
    )

    st.info(
        "Run: python src/evaluate.py"
    )

st.caption(
    "Validation metrics are calculated on matched validation samples. "
    "Lower MAE, RMSE and NASA Score are better."
)

# ==================================================
# 18. ACTUAL VS PREDICTED RUL
# ==================================================

st.divider()

st.subheader("🎯 Actual vs Predicted RUL")

st.metric(
    "Actual RUL - Test Dataset",
    f"{actual_value:.2f} cycles"
)

st.write(
    f"Random Forest Prediction: **{rf_prediction:.2f} cycles**"
)

if not np.isnan(lstm_prediction):

    st.write(
        f"LSTM Prediction: **{lstm_prediction:.2f} cycles**"
    )

    lstm_error = abs(
        actual_value - lstm_prediction
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "LSTM Absolute Error",
            f"{lstm_error:.2f} cycles"
        )

    with col2:

        st.metric(
            "Random Forest Absolute Error",
            f"{abs(actual_value - rf_prediction):.2f} cycles"
        )

else:

    st.metric(
        "Random Forest Absolute Error",
        f"{abs(actual_value - rf_prediction):.2f} cycles"
    )

st.caption(
    "Actual RUL is the ground-truth label for this selected test engine. "
    "Predictions are capped at 125 cycles because training targets "
    "were capped at 125."
)

# ==================================================
# 19. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style='text-align:center; color:#94a3b8;'>
        NASA C-MAPSS | Predictive Maintenance Project
        <br>
        Machine Learning: Random Forest & LSTM
    </div>
    """,
    unsafe_allow_html=True
)