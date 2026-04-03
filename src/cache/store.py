"""Simple file-based cache using JSONL."""
import json
import os
from pathlib import Path
from typing import Optional, Any


class SimpleCache:
    """Append-only JSONL cache for entities and KG facts."""
    
    def __init__(self, cache_file: str = "cache/cache.jsonl"):
        self.cache_file = Path(cache_file)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._memory_cache = {}
        self._load_all()
    
    def _load_all(self):
        """Load all cached entries into memory."""
        if not self.cache_file.exists():
            return
        
        with open(self.cache_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    key = entry.get('key')
                    if key:
                        self._memory_cache[key] = entry.get('value')
                except json.JSONDecodeError:
                    continue
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        return self._memory_cache.get(key)
    
    def set(self, key: str, value: Any):
        """Save value to cache (append to file)."""
        if key in self._memory_cache:
            return  # Already cached
        
        self._memory_cache[key] = value
        
        entry = {"key": key, "value": value}
        with open(self.cache_file, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    def get_entity_candidates(self, entity_name: str) -> Optional[list]:
        """Get cached Wikidata candidates for entity name."""
        key = f"entity:{entity_name.lower()}"
        return self.get(key)
    
    def set_entity_candidates(self, entity_name: str, candidates: list):
        """Cache Wikidata candidates."""
        key = f"entity:{entity_name.lower()}"
        self.set(key, candidates)
    
    def get_kg_facts(self, entity_id: str) -> Optional[list]:
        """Get cached KG facts for entity ID (e.g., Q42)."""
        key = f"kg:{entity_id}"
        return self.get(key)
    
    def set_kg_facts(self, entity_id: str, facts: list):
        """Cache KG facts."""
        key = f"kg:{entity_id}"
        self.set(key, facts)


# Global cache instance
_cache_instance = None

def get_cache() -> SimpleCache:
    global _cache_instance
    if _cache_instance is None:
        from src.config import CACHE_FILE
        _cache_instance = SimpleCache(CACHE_FILE)
    return _cache_instance
