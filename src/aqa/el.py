import logging
import re
from typing import Any, Dict, List, Optional

import requests

from src.config import USER_AGENT, WIKIDATA_API_ENDPOINT
from src.utils.bge_reranker import BGEReranker

logger = logging.getLogger(__name__)


class WikidataLinker:
    """Entity Linking to Wikidata."""

    def __init__(self, strict_errors: bool = False):
        self.strict_errors = strict_errors
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': USER_AGENT,
            'Accept': 'application/json',
        })
        self.search_limit = 10
        self.top_k = 5
        self.use_reranker = True
        self.reranker_model = "BAAI/bge-reranker-large"

        if self.use_reranker:
            logger.info(f"Loading BGE reranker: {self.reranker_model}")
            self.reranker = BGEReranker.get_instance(self.reranker_model)

    def _rerank_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
    ):
        if not candidates:
            return candidates

        # Get descriptions (use label if no description)
        texts = [
            f"{c.get('label', '')} {c.get('description', '')}" if c.get('description') else c.get('label', '')
            for c in candidates
        ]

        scores = self.reranker.score(query, texts)

        # Add scores and sort
        for i, candidate in enumerate(candidates):
            candidate['rerank_score'] = scores[i]

        sorted_candidates = sorted(candidates, key=lambda x: x['rerank_score'], reverse=True)
        return sorted_candidates[:self.top_k]

    def search_wikidata_api(
        self,
        entity_name: str,
        limit: Optional[int] = None,
    ):
        params = {
            "action": "wbsearchentities",
            "format": "json",
            "language": "en",
            "search": entity_name,
            "limit": limit or self.search_limit,
        }

        try:
            response = self.session.get(url=WIKIDATA_API_ENDPOINT, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            candidates = []
            for item in data.get('search', []):
                candidates.append({
                    'id': item['id'],
                    'label': item.get('label', ''),
                    'description': item.get('description', ''),
                    'url': item.get('concepturi', ''),
                })
            return candidates

        except Exception as e:
            if self.strict_errors:
                raise
            print(f"Error searching entity '{entity_name}': {e}")
            return []

    def search_mediawiki(self, entity_name, limit=None):
        """
        Full-text search via MediaWiki's query+search API.
        This is the same search that powers wikidata.org/w/index.php?search=
        and does tokenized/stemmed matching, unlike wbsearchentities which
        only does prefix/label matching.
        """
        params = {
            "action": "query",
            "list": "search",
            "format": "json",
            "srsearch": entity_name,
            "srnamespace": "0",
            "srlimit": limit or self.search_limit,
        }
        try:
            response = self.session.get(url=WIKIDATA_API_ENDPOINT, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            qids = []
            for item in data.get("query", {}).get("search", []):
                qid = item.get("title", "")
                if re.match(r'^Q\d+$', qid):
                    qids.append(qid)
            if not qids:
                return []
            return self._enrich_qids(qids)
        except Exception as e:
            if self.strict_errors:
                raise
            logger.warning(f"MediaWiki search failed for '{entity_name}': {e}")
            return []

    def _enrich_qids(self, qids):
        """Batch-fetch labels and descriptions for QIDs via wbgetentities."""
        if not qids:
            return []
        batch_size = 50
        all_candidates = []
        for i in range(0, len(qids), batch_size):
            batch = qids[i:i + batch_size]
            params = {
                "action": "wbgetentities",
                "format": "json",
                "ids": "|".join(batch),
                "props": "labels|descriptions",
                "languages": "en",
                "languagefallback": "1",
            }
            try:
                response = self.session.get(url=WIKIDATA_API_ENDPOINT, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                for qid in batch:
                    entity_data = data.get("entities", {}).get(qid, {})
                    label = entity_data.get("labels", {}).get("en", {}).get("value", "")
                    description = entity_data.get("descriptions", {}).get("en", {}).get("value", "")
                    all_candidates.append({
                        'id': qid,
                        'label': label,
                        'description': description,
                        'url': f"https://www.wikidata.org/wiki/{qid}",
                    })
            except Exception as e:
                if self.strict_errors:
                    raise
                logger.warning(f"wbgetentities failed for batch starting at {i}: {e}")
                continue
        return all_candidates

    def link(self, entity: str, question: str):
        """Link a single entity mention to Wikidata via MediaWiki search and reranking."""
        candidates = self.search_mediawiki(entity)
        return self._rerank_candidates(question, candidates)


if __name__ == "__main__":
    linker = WikidataLinker()
    print("use reranker:")
    question = "When was the first album of the American band Typhoon released?"
    entities = ['Typhoon', 'American band Typhoon']

    for en in entities:
        print(en)
        candidates = linker.link(en, question)
        for cand in candidates:
            print(cand)
