import pandas as pd
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent


def check_missing_values(df):
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100
    missing_df = pd.DataFrame({'Missing': missing, 'Percent (%)': missing_percent})
    return missing_df[missing_df['Missing'] > 0]


def check_duplicates(df):
    return df.duplicated().sum()


def check_invalid_values(df):
    invalid_report = {}

    # Detect columns that should be numeric (existing numeric + text where >50% are numbers)
    expected_numeric = []
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            expected_numeric.append(col)
        else:
            if pd.to_numeric(df[col], errors='coerce').notna().mean() > 0.5:
                expected_numeric.append(col)

    for col in expected_numeric:
        coerced = pd.to_numeric(df[col], errors='coerce')

        # Masks for errors
        non_numeric_mask = df[col].notna() & coerced.isna()
        negative_mask = coerced < 0

        if non_numeric_mask.sum() > 0 or negative_mask.sum() > 0:
            invalid_report[col] = {
                'Non-numeric values': non_numeric_mask.sum(),
                'Negative values': negative_mask.sum()
            }

    return pd.DataFrame(invalid_report).T


def run_simplified_audit(filepath):
    df = pd.read_csv(filepath)
    print(f"Dataset size: {df.shape[0]} rows, {df.shape[1]} columns\n")

    print("** 1. MISSING DATA **")
    missing = check_missing_values(df)
    print("No missing values.\n" if missing.empty else f"{missing}\n")

    print("** 2. DUPLICATES **")
    print(f"Number of duplicated rows: {check_duplicates(df)}\n")

    print("** 3. INVALID VALUES (Negative and non-numeric fields in numeric columns) **")
    invalid = check_invalid_values(df)
    print("No invalid values.\n" if invalid.empty else f"{invalid}\n")


# Run the script
run_simplified_audit(
    PROJECT_DIR / "data" / "Fuel_Consumption_2000-2022.csv"
)