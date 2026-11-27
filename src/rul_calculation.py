
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Dataset location
DATA_DIR = Path("data/raw")

# Column names
columns = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load training data
train_df = pd.read_csv(
    DATA_DIR / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

print("===== RUL CALCULATION =====")

# Find maximum cycle of each engine
max_cycles = train_df.groupby("unit_id")["cycle"].max()

# Map maximum cycle to every row
train_df["max_cycle"] = train_df["unit_id"].map(max_cycles)

# Calculate Remaining Useful Life
train_df["RUL"] = (
    train_df["max_cycle"] - train_df["cycle"]
)

# Apply RUL cap of 125 cycles
# This is a commonly used modelling choice
train_df["RUL_capped"] = train_df["RUL"].clip(upper=125)

# Display results
print("\nFirst 10 RUL values:")
print(
    train_df[
        ["unit_id", "cycle", "max_cycle", "RUL", "RUL_capped"]
    ].head(10)
)

print("\nRUL Statistics:")
print(train_df["RUL"].describe())

# Create output folder
output_dir = Path("outputs/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# Save processed dataset
train_df.to_csv(
    output_dir / "train_with_rul.csv",
    index=False
)

# Plot RUL for engine 1
engine_1 = train_df[train_df["unit_id"] == 1]

plt.figure(figsize=(10, 5))
plt.plot(engine_1["cycle"], engine_1["RUL"])
plt.xlabel("Operating Cycle")
plt.ylabel("Remaining Useful Life")
plt.title("RUL Degradation - Engine 1")
plt.grid(True)

plot_dir = Path("outputs/plots")
plot_dir.mkdir(parents=True, exist_ok=True)

plt.savefig(plot_dir / "engine_1_rul.png")
plt.show()

print("\nRUL Calculation Completed Successfully!")
print("Processed dataset saved successfully!")