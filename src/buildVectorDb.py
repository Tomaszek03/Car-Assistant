"""Step 2: embed prepared documents and persist them in a local ChromaDB collection."""
from pathlib import Path
import json
import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
INPUT = ART / "vehicle_records.jsonl"
DB_DIR = ART / "chroma_db"
COLLECTION = "vehicle_fuel_consumption"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 128

if not INPUT.exists():
    raise FileNotFoundError("Run prepareRecords.py first.")
records = [json.loads(line) for line in INPUT.read_text(encoding="utf-8").splitlines() if line.strip()]
model = SentenceTransformer(MODEL_NAME)  # first run downloads the model; subsequent runs use cache
client = chromadb.PersistentClient(path=str(DB_DIR))
# Rebuild deterministically so reruns don't leave stale records behind.
try: client.delete_collection(COLLECTION)
except Exception: pass
collection = client.create_collection(
    name=COLLECTION,
    metadata={"description": "Vehicle fuel consumption and CO2 emissions records", "hnsw:space": "cosine"}
)
for start in range(0, len(records), BATCH_SIZE):
    batch = records[start:start+BATCH_SIZE]
    docs = [r["document"] for r in batch]
    embeddings = model.encode(
        docs,
        normalize_embeddings=True,
        show_progress_bar=False
    ).tolist()

    collection.add(
        ids=[r["id"] for r in batch],
        documents=docs,
        metadatas=[r["metadata"] for r in batch],
        embeddings=embeddings
    )
    print(f"Indexed {min(start+BATCH_SIZE, len(records))}/{len(records)}")
print(f"Collection '{COLLECTION}' contains {collection.count():,} records.")
print(f"Persisted database: {DB_DIR}")
