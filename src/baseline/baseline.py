
import time


class Baseline:

    def __init__(self, llm_client):
        self.llm_client = llm_client

    def create_prompt(self, question):

        return f"""
You are a helpful automotive assistant.

Your task is to help users make informed decisions
about vehicles by answering questions, recommending
suitable cars and comparing different vehicles.

Use your general knowledge to answer the user's question.

When making recommendations:
- Recommend only one vehicle: the single most suitable
  option based on the user's requirements.
- Consider all explicitly stated requirements.
- Ensure that the recommended vehicle satisfies
  these requirements.
- Explain briefly why the recommended vehicle is suitable.
- You may recommend any vehicle that fits the requirements.
- Do not limit your recommendations to a predefined list
  of vehicles.
- Do not provide alternative recommendations.

When comparing vehicles:
- Focus on the criteria specified by the user.
- Explain the most important differences.
- Clearly indicate which vehicle performs better
  according to the requested criteria.

Be factual and objective.
Do not invent specific technical specifications,
fuel consumption figures or CO2 emission values.
If you are uncertain about a particular fact,
clearly communicate that uncertainty.

User question:
{question}
"""

    def run(self, question):

        prompt = self.create_prompt(question)

        start_time = time.perf_counter()

        try:
            answer = self.llm_client.generate(prompt)

            generation_time = (
                time.perf_counter() - start_time
            )

            return {
                "answer": answer,
                "generation_time": generation_time,
                "error": None
            }

        except Exception as e:

            generation_time = (
                time.perf_counter() - start_time
            )

            return {
                "answer": None,
                "generation_time": generation_time,
                "error": str(e)
            }
