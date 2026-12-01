from pathlib import Path
import chromadb
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent
DB_DIR = PROJECT_DIR / "artifacts" / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection("vehicle_fuel_consumption")

result = collection.get(include=["metadatas"])

vehicle_classes = Counter()
transmissions = Counter()

for metadata in result["metadatas"]:
    vehicle_classes[metadata["vehicle_class"]] += 1
    transmissions[metadata["transmission"]] += 1

print("\nVEHICLE CLASSES:")
for value, count in sorted(vehicle_classes.items()):
    print(f"{value}: {count}")

print("\nTRANSMISSION CODES:")
for value, count in sorted(transmissions.items()):
    print(f"{value}: {count}")
