from typing import Any
from openai import OpenAI
from src.config import OPENAI_API_KEY, OPENAI_MODEL, OPENAI_URL


class LLMClient:
    def __init__(self, provider: str = "openai", strict_errors: bool = False):
        self.provider = provider
        self.strict_errors = strict_errors
        self.client: Any = None
        self.model_name = None

        print(f"Initializing LLM Client with provider: {self.provider}")

        if self.provider == "openai":
            self.client = OpenAI(
                base_url=OPENAI_URL,
                api_key=OPENAI_API_KEY,
            )
            self.model_name = OPENAI_MODEL
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def generate(self, prompt: str) -> str:
        """
        Hàm chung để gọi LLM.
        Input: prompt (string)
        Output: text trả về (string)
        """
        try:
            return self._call_openai_compatible(prompt)
        except Exception as e:
            if self.strict_errors:
                raise
            print(f"Error calling {self.provider}: {e}")
            return "Error: Could not generate response."

    def _call_openai_compatible(self, prompt: str) -> str:
        """Gọi endpoint OpenAI-compatible."""
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content


# --- Tạo một instance toàn cục ---
# Khi import file này, instance llm_client sẽ được tạo 1 lần duy nhất
llm_client = LLMClient(provider="openai")
