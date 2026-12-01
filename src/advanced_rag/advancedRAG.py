"""
Advanced RAG: metadata filtering combined with semantic retrieval.

- Recommendation questions: criteria extracted from the question are turned
  into a ChromaDB metadata filter, then semantic search runs on the
  remaining records.
- Comparison questions: every mentioned vehicle is matched to one database
  record, the requested metrics are compared in Python and the LLM only
  phrases the answer.
"""

import time

from src.basic_rag.basicRAG import BasicRAG
from src.advanced_rag.queryExtractor import QueryExtractor
from src.advanced_rag.metadataFilter import build_where
from src.advanced_rag.vehicleMatcher import VehicleMatcher


METRIC_NAMES = {
    "combined_l_100km": "combined fuel consumption (L/100 km)",
    "emissions_g_km": "CO2 emissions (g/km)"
}


class AdvancedRAG(BasicRAG):

    def __init__(self, llm_client):
        super().__init__(llm_client)

        self.query_extractor = QueryExtractor()
        self.vehicle_matcher = VehicleMatcher(self.collection)

    def run(self, question):
        """Retrieve relevant records and generate an answer."""

        total_start = time.perf_counter()
        criteria = None
        records = []
        comparison = None

        try:
            retrieval_start = time.perf_counter()

            comparison_request = self.query_extractor.extract_comparison(question)

            if comparison_request:
                criteria = comparison_request
                records = self.retrieve_comparison(comparison_request)
                comparison = self.compare_records(
                    records, comparison_request["metrics"]
                )
            else:
                criteria = self.query_extractor.extract(question)
                records = self.search(question, where=build_where(criteria))

                if not records:
                    raise ValueError(
                        "No vehicle records matched the metadata filters."
                    )

            retrieval_time = time.perf_counter() - retrieval_start

            if comparison_request:
                prompt = self.create_comparison_prompt(question, records, comparison)
            else:
                prompt = self.create_prompt(question, records)

            generation_start = time.perf_counter()
            answer = self.llm_client.generate(prompt)
            generation_time = time.perf_counter() - generation_start

            error = None

        except Exception as e:
            answer = None
            retrieval_time = None
            generation_time = None
            error = str(e)

        return {
            "answer": answer,
            "criteria": criteria,
            "retrieved_records": records,
            "comparison": comparison,
            "retrieval_time": retrieval_time,
            "generation_time": generation_time,
            "total_time": time.perf_counter() - total_start,
            "error": error
        }

    def retrieve_comparison(self, comparison_request):
        """Find one database record for every vehicle in the question."""

        records = []

        for vehicle in comparison_request["vehicles"]:
            record = self.vehicle_matcher.find(vehicle["text"], vehicle["year"])

            if record is None:
                raise ValueError(f"Vehicle not found: {vehicle['text']}")

            records.append(record)

        return records

    @staticmethod
    def compare_records(records, metrics):
        """For every metric find the vehicle with the lowest value."""

        comparison = []

        for metric in metrics:
            values = [record["metadata"][metric] for record in records]
            best_value = min(values)

            comparison.append({
                "metric": metric,
                "values": values,
                "best_vehicles": [
                    index for index, value in enumerate(values)
                    if value == best_value
                ]
            })

        return comparison

    @staticmethod
    def describe_vehicle(metadata):
        return (
            f"{metadata['year']} {metadata['make']} {metadata['model']} "
            f"({metadata['engine_size_l']} L, "
            f"transmission {metadata['transmission']})"
        )

    def create_comparison_prompt(self, question, records, comparison):
        """Build a prompt with matched records and pre-computed results."""

        names = [self.describe_vehicle(record["metadata"]) for record in records]

        vehicles = "\n\n".join(
            f"Vehicle {index}: {name}\n{record['document']}"
            for index, (name, record) in enumerate(zip(names, records), 1)
        )

        results = []
        for item in comparison:
            values = ", ".join(
                f"Vehicle {index}: {value}"
                for index, value in enumerate(item["values"], 1)
            )
            best = " and ".join(
                f"Vehicle {index + 1}" for index in item["best_vehicles"]
            )
            results.append(
                f"- {METRIC_NAMES[item['metric']]}: {values}. "
                f"Lowest value: {best}."
            )

        results = "\n".join(results)

        return f"""
You are a helpful automotive assistant.

Compare the vehicles below using only the provided records
and the pre-computed comparison results.

Vehicles from the database:
{vehicles}

Comparison results (lower is better):
{results}

Important rules:
- Clearly identify every vehicle.
- State the values of the compared metrics.
- Treat the comparison results as authoritative;
  do not recalculate or change them.
- Do not invent vehicle specifications.
- Keep the answer concise and factual.

User question:
{question}
"""
