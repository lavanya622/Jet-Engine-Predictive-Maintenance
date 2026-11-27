
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Dataset location
DATA_DIR = Path("data/raw")

columns = (
    ["unit_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load training dataset
train_df = pd.read_csv(
    DATA_DIR / "train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

print("\n===== DATASET ANALYSIS =====")

# 1. Number of engines
total_engines = train_df["unit_id"].nunique()
print("\nTotal Engines:", total_engines)

# 2. Cycle information
cycles = train_df.groupby("unit_id")["cycle"].max()

print("\nCycle Statistics:")
print(cycles.describe())

# 3. Missing values
print("\nMissing Values:")
print(train_df.isnull().sum().sum())

# 4. Dataset information
print("\nDataset Information:")
print(train_df.info())

# 5. Create output folder
output_dir = Path("outputs/plots")
output_dir.mkdir(parents=True, exist_ok=True)

# 6. Plot engine life distribution
plt.figure(figsize=(10, 5))
plt.hist(cycles, bins=20, edgecolor="black")
plt.title("Engine Life Cycle Distribution")
plt.xlabel("Total Operating Cycles")
plt.ylabel("Number of Engines")
plt.savefig(output_dir / "engine_life_distribution.png")
plt.show()

# 7. Plot sensor trend for engine 1
engine_1 = train_df[train_df["unit_id"] == 1]

plt.figure(figsize=(10, 5))
plt.plot(engine_1["cycle"], engine_1["sensor_2"])
plt.title("Sensor 2 Trend - Engine 1")
plt.xlabel("Operating Cycle")
plt.ylabel("Sensor 2 Value")
plt.savefig(output_dir / "sensor_2_engine_1.png")
plt.show()

print("\nEDA Completed Successfully!")
