"""Basic RAG: semantic retrieval from ChromaDB followed by LLM generation."""

from pathlib import Path
import json
import time

import chromadb
from sentence_transformers import SentenceTransformer


# Configuration
PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
DB_DIR = PROJECT_DIR / "artifacts" / "chroma_db"

COLLECTION_NAME = "vehicle_fuel_consumption"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5


class BasicRAG:

    def __init__(self, llm_client):
        self.llm_client = llm_client

        # Connect to the existing persistent vector database.
        self.chroma_client = chromadb.PersistentClient(
            path=str(DB_DIR)
        )

        self.collection = self.chroma_client.get_collection(
            name=COLLECTION_NAME
        )

        # Load the same embedding model used during indexing.
        self.embedding_model = SentenceTransformer(
            EMBEDDING_MODEL
        )

    def search(self, question, where=None):
        """Semantic search, optionally restricted by a metadata filter."""

        query_embedding = self.embedding_model.encode(
            [question],
            normalize_embeddings=True
        ).tolist()

        result = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(TOP_K, self.collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        return [
            {
                "id": record_id,
                "document": document,
                "metadata": metadata,
                "distance": distance
            }
            for record_id, document, metadata, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0]
            )
        ]

    def retrieve(self, question):
        """Retrieve the top-k semantically similar vehicle records."""

        start_time = time.perf_counter()
        records = self.search(question)
        retrieval_time = time.perf_counter() - start_time

        return records, retrieval_time

    def create_prompt(self, question, records):
        """Build a prompt containing the retrieved vehicle records."""

        context_parts = []

        for index, record in enumerate(records, 1):
            metadata = json.dumps(
                record["metadata"],
                ensure_ascii=False
            )

            context_parts.append(
                f"Record {index}:\n"
                f"{record['document']}\n"
                f"Metadata: {metadata}"
            )

        context = "\n\n".join(context_parts)

        return f"""
You are a helpful automotive assistant.

Your task is to help users make informed decisions
about vehicles by answering questions, recommending
suitable cars and comparing different vehicles.

Use the retrieved vehicle records below as the primary
source of factual information about vehicle specifications.

When making recommendations:
- Recommend only one vehicle: the single most suitable
  option based on the user's requirements.
- Consider all explicitly stated requirements.
- Do not recommend a vehicle that fails to meet
  any explicitly stated requirement.
- Explain briefly why the recommended vehicle is suitable.
- Do not provide alternative recommendations.

When comparing vehicles:
- Focus on the criteria specified by the user.
- Explain the most important differences.
- Clearly indicate which vehicle performs better
  according to the requested criteria.

Important rules:
- Base vehicle specifications on the retrieved records.
- Do not invent technical specifications, fuel consumption
  figures or CO2 emission values.
- Do not assume that a vehicle satisfies a requirement
  if the retrieved records do not support it.
- If the retrieved records do not provide sufficient
  information, clearly communicate this limitation.
- Be factual and objective.

Retrieved vehicle records:
{context}

User question:
{question}
"""

    def run(self, question):
        """Retrieve relevant records and generate an answer."""

        total_start = time.perf_counter()

        try:
            records, retrieval_time = self.retrieve(question)

            if not records:
                raise ValueError("No vehicle records were retrieved.")

            prompt = self.create_prompt(question, records)

            generation_start = time.perf_counter()

            answer = self.llm_client.generate(prompt)

            generation_time = (
                time.perf_counter() - generation_start
            )

            total_time = time.perf_counter() - total_start

            return {
                "answer": answer,
                "retrieval_time": retrieval_time,
                "generation_time": generation_time,
                "total_time": total_time,
                "retrieved_records": records,
                "error": None
            }

        except Exception as e:
            total_time = time.perf_counter() - total_start

            return {
                "answer": None,
                "retrieval_time": None,
                "generation_time": None,
                "total_time": total_time,
                "retrieved_records": [],
                "error": str(e)
            }
