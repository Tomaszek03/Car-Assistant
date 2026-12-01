import pandas as pd

from src.experiment import INPUT_FILE
from src.advanced_rag.queryExtractor import QueryExtractor
from src.advanced_rag.metadataFilter import build_where


extractor = QueryExtractor()

for row in pd.read_csv(INPUT_FILE).itertuples():
    print(f"\n{row.id}: {row.question}")

    comparison = extractor.extract_comparison(row.question)

    if comparison:
        print(f"COMPARISON: {comparison}")
    else:
        criteria = extractor.extract(row.question)
        print(f"CRITERIA: {criteria}")
        print(f"WHERE:    {build_where(criteria)}")
