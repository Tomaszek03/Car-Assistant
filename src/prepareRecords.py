"""Step 1: validate CSV and create one text document + metadata per vehicle record."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "Fuel_Consumption_2000-2022_cleaned.csv"
OUT = ROOT / "artifacts"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV)
required = ["YEAR","MAKE","MODEL","VEHICLE CLASS","ENGINE SIZE","CYLINDERS","TRANSMISSION","FUEL",
            "FUEL CONSUMPTION","HWY (L/100 km)","COMB (L/100 km)","COMB (mpg)","EMISSIONS"]
missing = sorted(set(required) - set(df.columns))
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Defensive cleanup: preserve meaningful categories; remove empty rows and exact duplicate records.
df = df.dropna(subset=required).drop_duplicates().reset_index(drop=True)
def clean_text(v):
    return str(v).strip()

def fmt(v):
    if isinstance(v, (float,)): return f"{v:g}"
    return str(v)

records = []
for i, row in df.iterrows():
    # Human-readable semantic document; values and units are explicit for embedding retrieval.
    doc = (
        f"Vehicle model: {clean_text(row['YEAR'])} {clean_text(row['MAKE'])} {clean_text(row['MODEL'])}. "
        f"Vehicle class: {clean_text(row['VEHICLE CLASS'])}. "
        f"Engine size: {fmt(row['ENGINE SIZE'])} L; cylinders: {fmt(row['CYLINDERS'])}; "
        f"transmission code: {clean_text(row['TRANSMISSION'])}; fuel code: {clean_text(row['FUEL'])}. "
        f"Fuel consumption: {fmt(row['FUEL CONSUMPTION'])} L/100 km. "
        f"Highway consumption: {fmt(row['HWY (L/100 km)'])} L/100 km. "
        f"Combined consumption: {fmt(row['COMB (L/100 km)'])} L/100 km "
        f"({fmt(row['COMB (mpg)'])} mpg). CO2 emissions: {fmt(row['EMISSIONS'])} g/km."
    )
    # Chroma metadata supports scalar values. Keep original category labels and numeric fields.
    metadata = {
        "year": int(row["YEAR"]), "make": clean_text(row["MAKE"]), "model": clean_text(row["MODEL"]),
        "vehicle_class": clean_text(row["VEHICLE CLASS"]), "engine_size_l": float(row["ENGINE SIZE"]),
        "cylinders": int(row["CYLINDERS"]), "transmission": clean_text(row["TRANSMISSION"]),
        "fuel_code": clean_text(row["FUEL"]), "fuel_consumption_l_100km": float(row["FUEL CONSUMPTION"]),
        "highway_l_100km": float(row["HWY (L/100 km)"]), "combined_l_100km": float(row["COMB (L/100 km)"]),
        "combined_mpg": int(row["COMB (mpg)"]), "emissions_g_km": int(row["EMISSIONS"]),
        "record_id": f"vehicle_{i:05d}"
    }
    records.append({"id": metadata["record_id"], "document": doc, "metadata": metadata})

jsonl = OUT / "vehicle_records.jsonl"
with jsonl.open("w", encoding="utf-8") as f:
    for rec in records: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"Saved {len(records):,} records to {jsonl}")
print("Example record:")
print(json.dumps(records[0], ensure_ascii=False, indent=2))
