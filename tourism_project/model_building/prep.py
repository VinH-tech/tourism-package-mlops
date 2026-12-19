"""
Data Preparation
----------------
1. Load the registered dataset directly from the repository data folder.
2. Clean it: drop columns that carry no predictive signal, fix inconsistent
   labels, remove duplicate customer records.
3. Split into stratified train/test sets and save them locally as CSV files
   (Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv).

In GitHub Actions these four files are uploaded as the "data-splits" workflow
artifact so the model-training job can download them.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"
TEST_SIZE = 0.20      # 80/20 split
RANDOM_STATE = 42     # fixed seed so every pipeline run is reproducible

# Columns removed and why:
#   Unnamed: 0  -> row index saved by pandas, not a customer attribute
#   CustomerID  -> unique identifier, no predictive meaning
#   Designation -> maps one-to-one onto ProductPitched (Executive=Basic,
#                  Manager=Deluxe, Senior Manager=Standard, AVP=Super Deluxe,
#                  VP=King), so it adds no information beyond ProductPitched
DROP_COLUMNS = ["Unnamed: 0", "CustomerID", "Designation"]

# 1. Load from the repository data folder
df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset: {df.shape}")

# 2a. Remove unnecessary columns (ignore any that are absent)
df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])
print(f"Dropped columns: {DROP_COLUMNS}")

# 2b. Align category labels with the data dictionary. The raw CSV is never
#     edited: the fixes live here so every pipeline run applies them the same way.
#     - Gender should be Male/Female: 'Fe Male' is a typo for 'Female'
#     - MaritalStatus should be Single/Married/Divorced: 'Unmarried' -> 'Single'
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})
print("Standardized labels: Gender 'Fe Male'->'Female', "
      "MaritalStatus 'Unmarried'->'Single'")
print(f"  Gender values:        {sorted(df['Gender'].unique())}")
print(f"  MaritalStatus values: {sorted(df['MaritalStatus'].unique())}")

# 2c. Remove exact duplicate records (same customer profile and outcome)
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {before - len(df)} duplicate rows -> {len(df)} rows remain")

# 2d. Safety net: drop any rows with a missing target
df = df.dropna(subset=[TARGET])

# 3. Stratified split keeps the ~19% purchase rate equal in train and test
X = df.drop(columns=[TARGET])
y = df[TARGET]
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# Save locally; the workflow uploads these as an artifact
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print(f"Train: {Xtrain.shape}, purchase rate {ytrain.mean():.2%}")
print(f"Test:  {Xtest.shape}, purchase rate {ytest.mean():.2%}")
print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")
