import pandas as pd
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"


def clean_dataset(filepath, output_filepath):
    # Load the dataset
    df = pd.read_csv(filepath)

    # 1. Remove duplicated rows
    df = df.drop_duplicates()

    # 2. Remove rows with missing values (NaN)
    df = df.dropna()

    # 3. Filter numeric columns to remove invalid data (negative and non-numeric values)
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df[df[col] >= 0]

    # 4. Save the cleaned dataset to a new CSV file
    df.to_csv(output_filepath, index=False)

    return df


# Execute the function with paths anchored to the project directory.
cleaned_df = clean_dataset(
    DATA_DIR / "Fuel_Consumption_2000-2022.csv",
    DATA_DIR / "Fuel_Consumption_2000-2022_cleaned.csv"
)
print(f"Dataset cleaned successfully.")
print(f"Cleaned dataset size: {cleaned_df.shape[0]} rows.")