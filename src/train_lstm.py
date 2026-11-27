
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("===== LSTM MODEL TRAINING =====")

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Settings
SEQUENCE_LENGTH = 30
EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.001

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", device)

# Load preprocessed data
data_path = Path("outputs/processed/train_preprocessed.csv")

if not data_path.exists():
    raise FileNotFoundError(
        "Preprocessed dataset not found. Run preprocessing.py first."
    )

df = pd.read_csv(data_path)

# Load feature names
with open("models/feature_columns.txt", "r") as file:
    features = file.read().splitlines()

# Split engines, not individual rows
engine_ids = df["unit_id"].unique()

train_ids, val_ids = train_test_split(
    engine_ids,
    test_size=0.2,
    random_state=42
)

# Create sequences separately for each engine
def create_sequences(data, feature_columns, sequence_length):
    X_sequences = []
    y_values = []

    for unit_id, group in data.groupby("unit_id"):
        group = group.sort_values("cycle")

        values = group[feature_columns].to_numpy(dtype=np.float32)
        targets = group["RUL_capped"].to_numpy(dtype=np.float32)

        for end in range(sequence_length, len(group) + 1):
            X_sequences.append(values[end - sequence_length:end])
            y_values.append(targets[end - 1])

    return (
        np.asarray(X_sequences, dtype=np.float32),
        np.asarray(y_values, dtype=np.float32)
    )

train_df = df[df["unit_id"].isin(train_ids)]
val_df = df[df["unit_id"].isin(val_ids)]

X_train, y_train = create_sequences(
    train_df, features, SEQUENCE_LENGTH
)

X_val, y_val = create_sequences(
    val_df, features, SEQUENCE_LENGTH
)

print("\nTraining sequences:", X_train.shape)
print("Validation sequences:", X_val.shape)

if len(X_train) == 0 or len(X_val) == 0:
    raise ValueError("Not enough rows to create LSTM sequences.")

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train)
y_train_tensor = torch.tensor(y_train).unsqueeze(1)

X_val_tensor = torch.tensor(X_val)
y_val_tensor = torch.tensor(y_val).unsqueeze(1)

train_dataset = TensorDataset(
    X_train_tensor, y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Define LSTM model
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

        prediction = self.fc(last_output)

        return prediction

model = LSTMRegressor(
    input_size=len(features)
).to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Training
print("\nTraining Started...")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        predictions = model(batch_X)

        loss = criterion(predictions, batch_y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Training Loss: {average_loss:.4f}"
    )

# Validation
model.eval()

with torch.no_grad():

    val_predictions = model(
        X_val_tensor.to(device)
    ).cpu().numpy().flatten()

# Calculate metrics
mae = mean_absolute_error(y_val, val_predictions)

rmse = np.sqrt(
    mean_squared_error(y_val, val_predictions)
)

print("\n===== LSTM MODEL PERFORMANCE =====")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))

# Save model
Path("models").mkdir(exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_size": len(features),
        "sequence_length": SEQUENCE_LENGTH,
        "features": features
    },
    "models/lstm_model.pth"
)

print("\nLSTM model saved successfully!")
print("LSTM Training Completed!")