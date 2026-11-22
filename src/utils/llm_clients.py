from typing import Any
from google import genai
from openai import OpenAI
from src.config import (
    LLM_PROVIDER, GEMINI_API_KEY, GEMINI_MODEL, OLLAMA_URL,
    OPENAI_API_KEY, OPENAI_MODEL, OPENAI_URL,
    LOCAL_LLM_URL, LOCAL_LLM_MODEL,
    OLLAMA_URL, OLLAMA_MODEL
)

class LLMClient:
    def __init__(self, provider, strict_errors: bool = False):
        self.provider =  provider
        self.strict_errors = strict_errors
        self.client: Any = None
        self.model_name = None
        
        print(f"Initializing LLM Client with provider: {self.provider}")

        if self.provider == "gemini":
            self.client = genai.Client(api_key=GEMINI_API_KEY)
            self.model_name = GEMINI_MODEL
            
        elif self.provider == "openai":
            self.client = OpenAI(
                base_url=OPENAI_URL,
                api_key=OPENAI_API_KEY
            )
            self.model_name = OPENAI_MODEL
            
        elif self.provider == "local":
            # Local LLM (Llama.cpp, Ollama) dùng OpenAI client với base_url khác
            # Llama.cpp server thường chạy ở localhost:8080
            # api_key có thể để tùy ý (ví dụ "sk-xxx") vì server local thường không check
            self.client = OpenAI(
                base_url=LOCAL_LLM_URL,
            )
            self.model_name = LOCAL_LLM_MODEL

        elif self.provider == "ollama":
            self.client = OpenAI(
                base_url=OLLAMA_URL,
            )
            self.model_name = OLLAMA_MODEL
            
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def generate(self, prompt) -> str:
        """
        Hàm chung để gọi LLM. 
        Input: prompt (string)
        Output: text trả về (string)
        """
        try:
            if self.provider == "gemini":
                return self._call_gemini(prompt)
            else:
                # OpenAI và Local dùng chung logic
                return self._call_openai_compatible(prompt)
        except Exception as e:
            if self.strict_errors:
                raise
            print(f"Error calling {self.provider}: {e}")
            return "Error: Could not generate response."

    def _call_gemini(self, prompt) -> str:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return response.text

    def _call_openai_compatible(self, prompt) -> str:
        """
        Dùng cho cả OpenAI chính chủ và Local LLM (Llama.cpp/Ollama)
        """
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            # messages=prompt,
            # temperature=0.0, # Giảm random để kết quả nhất quán cho RAG
        )
        return response.choices[0].message.content

# --- Tạo một instance toàn cục ---
# Khi import file này, instance llm_client sẽ được tạo 1 lần duy nhất
llm_client = LLMClient(provider="openai")
