# src/config.py
import os
from dotenv import load_dotenv
from pathlib import Path

dotenv_path = Path(__file__).parent.parent / ".env"

load_dotenv(dotenv_path=dotenv_path, override=True)

# --- LLM Settings ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = "levuphong2909/gpt-6-luna"
# OPENAI_MODEL = "qwen3.8-27b"
OPENAI_URL = "https://api.xah.io/v1"

# --- Wikidata ---
WIKIDATA_SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
WIKIDATA_API_ENDPOINT = "https://www.wikidata.org/w/api.php"
USER_AGENT = "AQA-Bot/1.0 (buivuduyhung2003@gmail.com)"

# --- Cache ---
CACHE_FILE = "cache/cache.jsonl"
