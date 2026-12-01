from src.llmClient import LLMClient
from src.basic_rag.basicRAG import BasicRAG
from src.experiment import run_experiment


if __name__ == "__main__":
    run_experiment(BasicRAG(LLMClient()), "basic_rag", "basic_rag_results.csv")
