"""Step 3: inspect semantic retrieval, metadata filters, and retrieved metadata."""
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "artifacts" / "chroma_db"
COLLECTION = "vehicle_fuel_consumption"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_collection(COLLECTION)
model = SentenceTransformer(MODEL_NAME)

def search(question, n=5, where=None):
    q_emb = model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()
    result = collection.query(
        query_embeddings=q_emb,
        n_results=n,
        where=where,
        include=["documents", "metadatas", "distances"]
    )
    print(f"\nQUESTION: {question}")
    if where: print(f"METADATA FILTER: {where}")
    for i, (doc, meta, dist) in enumerate(zip(result["documents"][0], result["metadatas"][0], result["distances"][0]), 1):
        print(f"\n{i}. cosine distance={dist:.4f} | {meta['year']} {meta['make']} {meta['model']}")
        print(doc)
        print("metadata:", meta)


if __name__ == "__main__":
    search(
        "Which vehicles have low combined fuel consumption and low CO2 emissions?",
        n=5
    )

    search(
        "Find a compact vehicle from 2018 with a 2.0 L engine",
        n=5,
        where={
            "$and": [
                {"year": {"$eq": 2018}},
                {"vehicle_class": {"$eq": "Compact"}},
                {"engine_size_l": {"$gte": 1.8}},
                {"engine_size_l": {"$lte": 2.2}}
            ]
        }
    )
