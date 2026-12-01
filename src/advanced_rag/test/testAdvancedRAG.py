"""End-to-end check of Advanced RAG (requires a running Ollama server)."""

from src.llmClient import LLMClient
from src.advanced_rag.advancedRAG import AdvancedRAG


rag = AdvancedRAG(LLMClient())

questions = [
    "Can you suggest a 2015 wagon with combined consumption under 6 L/100 km?",
    "Which has lower CO2 emissions: a 2009 Porsche Cayenne Turbo "
    "or a 2022 Volvo XC90 T6 AWD?",
]

for question in questions:
    result = rag.run(question)

    print(f"\nQUESTION: {question}")
    print(f"CRITERIA: {result['criteria']}")
    print("RETRIEVED RECORDS:")
    for record in result["retrieved_records"]:
        print(f"  {record['document']}")
    print(f"COMPARISON: {result['comparison']}")
    print(f"ANSWER:\n{result['answer']}")
    print(f"ERROR: {result['error']}")
