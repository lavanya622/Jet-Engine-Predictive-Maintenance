
from pathlib import Path
import pandas as pd

# Dataset folder location
DATA_DIR = Path("data/raw")

# Dataset file paths
train_path = DATA_DIR / "train_FD001.txt"
test_path = DATA_DIR / "test_FD001.txt"
rul_path = DATA_DIR / "RUL_FD001.txt"

# Check whether files exist
for file in [train_path, test_path, rul_path]:
    if not file.exists():
        raise FileNotFoundError(f"File not found: {file}")

# Create column names
columns = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load datasets
train_df = pd.read_csv(
    train_path, sep=r"\s+", header=None, names=columns
)

test_df = pd.read_csv(
    test_path, sep=r"\s+", header=None, names=columns
)

rul_df = pd.read_csv(
    rul_path, sep=r"\s+", header=None, names=["RUL"]
)

# Display dataset information
print("\n===== NASA C-MAPSS DATASET =====")

print("\nTraining Dataset Shape:")
print(train_df.shape)

print("\nTesting Dataset Shape:")
print(test_df.shape)

print("\nTest RUL Shape:")
print(rul_df.shape)

print("\nFirst 5 Training Rows:")
print(train_df.head())

print("\nDataset Loading Successful!")
