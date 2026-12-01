from pathlib import Path
import chromadb
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent
DB_DIR = PROJECT_DIR / "artifacts" / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection("vehicle_fuel_consumption")

print("COLLECTION METADATA")
print("Number of records:", collection.count())

result = collection.get(
    limit=3,
    include=["documents", "metadatas"]
)

for record_id, document, metadata in zip(
    result["ids"],
    result["documents"],
    result["metadatas"]
):
    print("\n------------------------------")
    print("ID:", record_id)
    print("DOCUMENT:", document)
    print("METADATA:", metadata)