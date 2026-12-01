from src.llmClient import LLMClient
from src.baseline.baseline import Baseline
from src.experiment import run_experiment


if __name__ == "__main__":
    run_experiment(Baseline(LLMClient()), "baseline", "baseline_results.csv")
