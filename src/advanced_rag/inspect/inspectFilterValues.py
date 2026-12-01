from pathlib import Path
import chromadb

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent
DB_DIR = PROJECT_DIR / "artifacts" / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection("vehicle_fuel_consumption")

result = collection.get(include=["metadatas"])

vehicle_classes = sorted({
    str(metadata["vehicle_class"])
    for metadata in result["metadatas"]
    if isinstance(metadata.get("vehicle_class"), str)
})

transmissions = sorted({
    str(metadata["transmission"])
    for metadata in result["metadatas"]
    if isinstance(metadata.get("transmission"), str)
})

print("VEHICLE CLASSES:")
for value in vehicle_classes:
    print(value)

print("\nTRANSMISSION CODES:")
for value in transmissions:
    print(value)

print(f"\nTOTAL RECORDS: {len(result['metadatas'])}")