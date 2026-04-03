# src/config.py
import os

# --- LLM Settings ---
# Chọn provider: "gemini", "openai", "local"
LLM_PROVIDER = "local" 

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "YOUR_GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_API_KEY")

# Model Names
GEMINI_MODEL = "gemini-2.5-flash" # Hoặc gemini-pro
OPENAI_MODEL = "gpt-4o-mini"      # Hoặc gpt-3.5-turbo

# Local LLM Settings (Llama.cpp / Ollama)
# Llama.cpp server thường chạy ở port 8080 hoặc 8000
LOCAL_LLM_URL = "http://localhost:8080/v1" 
LOCAL_LLM_MODEL = "Qwen3.5-4B-Q4_K_M" # Tên model tự đặt (không ảnh hưởng logic)

OLLAMA_URL = "127.0.0.1:11434"
OLLAMA_MODEL = "qwen3.5:4b"
# OLLAMA_MODEL = "qwen3.5:9b"

# Wikidata
WIKIDATA_SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
WIKIDATA_API_ENDPOINT = "https://www.wikidata.org/w/api.php"
USER_AGENT = "AQA-Bot/1.0 (your-email@example.com)"

# Cache & KG settings (giữ nguyên)
CACHE_FILE = "cache/cache.jsonl"

# DEFAULT_GLINER_MODEL="numind/NuNER_Zero-span"
DEFAULT_GLINER_MODEL="knowledgator/gliner-multitask-large-v0.5"
NER_LABELS = ["person", "organization", "location"]


OUTPUT_DIR = "outputs"
