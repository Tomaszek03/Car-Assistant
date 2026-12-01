from src.llmClient import LLMClient
from src.advanced_rag.advancedRAG import AdvancedRAG
from src.experiment import run_experiment


if __name__ == "__main__":
    run_experiment(
        AdvancedRAG(LLMClient()), "advanced_rag", "advanced_rag_results.csv"
    )
