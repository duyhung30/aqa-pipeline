# src/config.py
import os
from dotenv import load_dotenv
from pathlib import Path

dotenv_path = Path(__file__).parent.parent / ".env"

load_dotenv(dotenv_path=dotenv_path, override=True)

# --- LLM Settings ---
# Chọn provider: "gemini", "openai", "local"
LLM_PROVIDER = "local" 

# API Keys
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Model Names
GEMINI_MODEL = "gemini-2.5-flash" # Hoặc gemini-pro
# OPENAI_MODEL = "openai:gpt-4o"      # Hoặc gpt-3.5-turbo
# OPENAI_MODEL = "openai:gpt-4o-mini"      # Hoặc gpt-3.5-turbo
# OPENAI_MODEL = "tranhieu13102003/gpt-6-luna"      # Hoặc gpt-3.5-turbo
# OPENAI_MODEL = "tuanxedich28/gpt-6-luna"
OPENAI_MODEL = "mainnewnol/gpt-6-luna"
# OPENAI_MODEL = "gpt-6-luna"
# OPENAI_MODEL = "openai/gpt-6-luna"

# OPENAI_URL = "https://api.sv2.llm.ai.vn/v1"
OPENAI_URL = "https://api.xah.io/v1"

# Local LLM Settings (Llama.cpp / Ollama)
LOCAL_LLM_URL = "http://localhost:8080/v1" 
LOCAL_LLM_MODEL = "Qwen3.5-4B-Q4_K_M"

OLLAMA_URL = "http://localhost:11434/v1/"
OLLAMA_MODEL = "qwen3.5:4b"
# OLLAMA_MODEL = "qwen3.5:9b"

# Wikidata
WIKIDATA_SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
WIKIDATA_API_ENDPOINT = "https://www.wikidata.org/w/api.php"
USER_AGENT = "AQA-Bot/1.0 (buivuduyhung2003@gmail.com)"

# Cache & KG settings (giữ nguyên)
CACHE_FILE = "cache/cache.jsonl"

# DEFAULT_GLINER_MODEL="numind/NuNER_Zero-span"
DEFAULT_GLINER_MODEL="knowledgator/gliner-multitask-large-v0.5"
NER_LABELS = ["person", "organization", "location"]


OUTPUT_DIR = "outputs"
