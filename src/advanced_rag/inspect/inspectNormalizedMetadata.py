from pathlib import Path
from collections import Counter
import chromadb
import re

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent
DB_DIR = PROJECT_DIR / "artifacts" / "chroma_db"

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection("vehicle_fuel_consumption")

result = collection.get(include=["metadatas"])



def normalize_vehicle_class(value):
    value = value.upper().strip()
    value = value.replace(":", " - ")
    value = " ".join(value.split())

    aliases = {
        "FULL - SIZE": "FULL-SIZE",
        "MID - SIZE": "MID-SIZE",
        "TWO - SEATER": "TWO-SEATER",
        "STATION WAGON - MID - SIZE": "STATION WAGON - MID-SIZE",
        "PICKUP TRUCK: SMALL": "PICKUP TRUCK - SMALL",
        "PICKUP TRUCK: STANDARD": "PICKUP TRUCK - STANDARD",
    }

    return aliases.get(value, value)



def classify_transmission(code):
    code = code.upper()

    if code.startswith("AM"):
        return "AUTOMATED_MANUAL"
    elif code.startswith("AS"):
        return "AUTOMATIC"
    elif code.startswith("AV"):
        return "AUTOMATIC"
    elif code.startswith("A"):
        return "AUTOMATIC"
    elif code.startswith("M"):
        return "MANUAL"

    return "UNKNOWN"


classes = Counter()
transmissions = Counter()

for metadata in result["metadatas"]:
    vehicle_class = normalize_vehicle_class(
        metadata["vehicle_class"]
    )
    transmission_type = classify_transmission(
        metadata["transmission"]
    )

    classes[vehicle_class] += 1
    transmissions[transmission_type] += 1


print("\nNORMALIZED VEHICLE CLASSES:")
for value, count in sorted(classes.items()):
    print(f"{value}: {count}")

print("\nTRANSMISSION CATEGORIES:")
for value, count in sorted(transmissions.items()):
    print(f"{value}: {count}")

print("\nTOTAL RECORDS:", sum(classes.values()))
