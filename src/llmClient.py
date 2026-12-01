import ollama


class LLMClient:

    def __init__(
        self,
        model="qwen3:1.7b",
        temperature=0
    ):
        self.model = model
        self.temperature = temperature

    def generate(self, prompt):

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            think=False,
            options={
                "temperature": self.temperature
            }
        )

        return response.message.content
