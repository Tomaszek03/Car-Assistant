from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent

df = pd.read_csv(
    PROJECT_DIR / "data" / "50_test_questions_reference_answers.csv"
)

for _, row in df.iterrows():
    print(f"\n{row['id']} [{row['category']}]")
    print(row["question"])
