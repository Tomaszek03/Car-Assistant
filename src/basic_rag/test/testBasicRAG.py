from src.llmClient import LLMClient
from src.basic_rag.basicRAG import BasicRAG

llm_client = LLMClient(
    model="qwen3:1.7b",
    temperature=0
)

basic_rag = BasicRAG(llm_client)

question = "Can you suggest a 2015 small SUV with a 2.0 L engine and combined consumption below 9 L/100 km?"

result = basic_rag.run(question)

print("\nGenerated answer:")
print(result["answer"])

print(f"\nRetrieval time: {result['retrieval_time']:.2f}s")
print(f"Generation time: {result['generation_time']:.2f}s")
print(f"Total time: {result['total_time']:.2f}s")

if result["error"]:
    print(f"ERROR: {result['error']}")