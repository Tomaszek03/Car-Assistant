from src.advanced_rag.queryExtractor import QueryExtractor
from src.advanced_rag.metadataFilter import build_where

extractor = QueryExtractor()

questions = [
    "Can you suggest a 2015 small SUV with a 2.0 L engine and combined consumption below 9 L/100 km?",
    "Which 2016 minicompact offers a 1.4 L engine and an automatic gearbox?",
    "Can you suggest a 2021 standard pickup with a 5.3 L eight-cylinder engine?",
    "Can you suggest a 2015 wagon with combined consumption under 6 L/100 km?"
]

for question in questions:
    criteria = extractor.extract(question)
    where = build_where(criteria)

    print(f"\nQUESTION: {question}")
    print(f"CRITERIA: {criteria}")
    print(f"WHERE: {where}")