"""Run one assistant variant on the 50 test questions and save results."""

import json
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "data" / "50_test_questions_reference_answers.csv"
OUTPUT_DIR = PROJECT_DIR / "artifacts"


def format_time(seconds):
    return "-" if seconds is None else f"{seconds:.2f}s"


def run_experiment(system, variant, output_file_name):
    """Ask `system` every test question; results are saved after each one."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / output_file_name

    test_df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    total_questions = len(test_df)
    print(f"Loaded {total_questions} questions.")

    results = []

    for number, row in enumerate(test_df.itertuples(), 1):
        print(f"\nProcessing {number}/{total_questions}: {row.id}")

        result = system.run(row.question)
        records = result.get("retrieved_records", [])

        results.append({
            "question_id": row.id,
            "category": row.category,
            "variant": variant,
            "question": row.question,
            "reference_answer": row.reference_answer,
            "generated_answer": result["answer"],
            "retrieval_time": result.get("retrieval_time"),
            "generation_time": result.get("generation_time"),
            "total_time": result.get("total_time"),
            "retrieved_record_ids": json.dumps(
                [record["id"] for record in records]
            ),
            "retrieved_contexts": json.dumps(
                [
                    {
                        "document": record["document"],
                        "metadata": record["metadata"]
                    }
                    for record in records
                ],
                ensure_ascii=False
            ),
            "error": result["error"]
        })

        pd.DataFrame(results).to_csv(
            output_file, index=False, encoding="utf-8-sig"
        )

        if result["error"] is None:
            print(
                f"OK | retrieval: {format_time(result.get('retrieval_time'))}"
                f" | generation: {format_time(result.get('generation_time'))}"
            )
        else:
            print(f"ERROR: {result['error']}")

    failed = sum(1 for result in results if result["error"] is not None)

    print("\n--------------------------------")
    print(f"{variant.upper()} EXPERIMENT COMPLETED")
    print(f"Successful: {total_questions - failed}, failed: {failed}")
    print(f"Results saved to: {output_file}")
