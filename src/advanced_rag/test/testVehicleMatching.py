
import csv
from pathlib import Path

import chromadb

from src.basic_rag.basicRAG import DB_DIR, COLLECTION_NAME
from src.advanced_rag.queryExtractor import QueryExtractor
from src.advanced_rag.vehicleMatcher import VehicleMatcher


def main():
    # Connect to the existing ChromaDB collection
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    # Initialize the components being tested
    query_extractor = QueryExtractor()
    vehicle_matcher = VehicleMatcher(collection)

    # Load the test questions
    project_root = Path(__file__).resolve().parents[3]
    questions_path = (
        project_root / "data" / "50_test_questions_reference_answers.csv"
    )

    with open(questions_path, encoding="utf-8-sig", newline="") as file:
        questions = list(csv.DictReader(file))

    comparison_questions = [
        row for row in questions
        if row["category"] == "comparison"
    ]

    successful = 0
    failed = 0

    for row in comparison_questions:
        question_id = row["id"]
        question = row["question"]

        print(f"\n{'=' * 70}")
        print(f"{question_id}: {question}")

        comparison_request = query_extractor.extract_comparison(question)

        if not comparison_request:
            print("ERROR: QueryExtractor did not recognize the comparison.")
            failed += 1
            continue

        for vehicle in comparison_request["vehicles"]:
            record = vehicle_matcher.find(
                vehicle["text"],
                vehicle["year"]
            )

            if record is None:
                print(f"\nNOT FOUND: {vehicle['text']}")
                failed += 1
                continue

            metadata = record["metadata"]

            print(f"\nRequested: {vehicle['text']}")
            print(
                f"Found: {metadata.get('year')} "
                f"{metadata.get('make')} "
                f"{metadata.get('model')}"
            )
            print(f"Engine: {metadata.get('engine_size_l')} L")
            print(f"Transmission: {metadata.get('transmission')}")
            print(
                f"Combined consumption: "
                f"{metadata.get('combined_l_100km')} L/100 km"
            )
            print(f"CO2: {metadata.get('emissions_g_km')} g/km")

            successful += 1

    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"Successfully matched: {successful}")
    print(f"Failed matches: {failed}")
    print(f"Total vehicles: {successful + failed}")


if __name__ == "__main__":
    main()
