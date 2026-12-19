"""
Data Registration
-----------------
Registers the raw tourism dataset that lives inside the GitHub repository
(tourism_project/data/tourism.csv).

"Registering" here means: confirm the file exists, confirm it has the schema
we expect, run basic data-quality checks and print a summary. If any check
fails the script exits with a non-zero code, which makes the GitHub Actions
job fail and stops every downstream job (prep, training, model commit).
"""
import os
import sys

import pandas as pd

# Path of the dataset inside the repository (relative to the repo root)
DATA_PATH = "tourism_project/data/tourism.csv"

# Columns the rest of the pipeline relies on (from the data dictionary)
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]
TARGET = "ProdTaken"
MIN_ROWS = 1000  # guard against an empty or truncated file


def fail(message: str) -> None:
    """Print an error and stop the pipeline."""
    print(f"[FAIL] {message}")
    sys.exit(1)


def main() -> None:
    print("=" * 60)
    print("DATA REGISTRATION: Tourism Package Prediction")
    print("=" * 60)

    # 1. The file must exist in the repo
    if not os.path.exists(DATA_PATH):
        fail(f"Dataset not found at {DATA_PATH}")
    print(f"[OK] Dataset found: {DATA_PATH} "
          f"({os.path.getsize(DATA_PATH) / 1024:.1f} KB)")

    df = pd.read_csv(DATA_PATH)

    # 2. Schema check: every expected column must be present
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        fail(f"Missing expected columns: {missing}")
    print(f"[OK] All {len(EXPECTED_COLUMNS)} expected columns present")

    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        print(f"[INFO] Extra columns (will be dropped in prep): {extra}")

    # 3. Volume check
    if len(df) < MIN_ROWS:
        fail(f"Only {len(df)} rows; expected at least {MIN_ROWS}")
    print(f"[OK] Row count: {len(df)}")

    # 4. Target check: must be binary 0/1 with no missing values
    if df[TARGET].isna().any():
        fail("Target column has missing values")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        fail(f"Target has unexpected values: {sorted(df[TARGET].unique())}")
    print("[OK] Target is binary (0/1)")

    # 5. Primary key check
    if df["CustomerID"].duplicated().any():
        fail("Duplicate CustomerID values found")
    print("[OK] CustomerID is unique")

    # ---------------- Summary ----------------
    print("\n--- Dataset summary ---")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("\nTarget distribution (ProdTaken):")
    print(df[TARGET].value_counts().rename({0: "Not purchased", 1: "Purchased"})
          .to_string())
    print(f"Purchase rate: {df[TARGET].mean():.2%}")
    print(f"\nTotal missing values: {int(df.isna().sum().sum())}")

    print("\nColumn types:")
    print(df[EXPECTED_COLUMNS].dtypes.to_string())

    print("\nCategorical columns (unique values):")
    for col in df[EXPECTED_COLUMNS].select_dtypes(exclude="number").columns:
        print(f"  {col}: {sorted(df[col].astype(str).unique())}")

    print("\nNumeric columns (describe):")
    print(df[EXPECTED_COLUMNS].describe().T[["mean", "min", "max"]].round(2)
          .to_string())

    print("\nDataset registered successfully.")


if __name__ == "__main__":
    main()
