import logging
import requests
import torch
import re
import numpy as np
from typing import List, Dict, Any, Optional
from src.config import WIKIDATA_API_ENDPOINT, WIKIDATA_SPARQL_ENDPOINT, USER_AGENT
from SPARQLWrapper import SPARQLWrapper, JSON
from src.utils.bge_reranker import BGEReranker

logger = logging.getLogger(__name__)

class CandidatesReranker:
    def __init__(self, model_name="BAAI/bge-reranker-large", topk=5):
        assert model_name in ["BAAI/bge-reranker-base", "BAAI/bge-reranker-large", "BAAI/bge-reranker-v2-m3"], "Model name not supported"
        self.model_name = model_name
        # from transformers import AutoModelForSequenceClassification, AutoTokenizer
        #
        # self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # self.reranker = AutoModelForSequenceClassification.from_pretrained(model_name)
        # self.reranker.eval()

        bge = BGEReranker.get_instance(model_name)
        self.tokenizer = bge.tokenizer
        self.reranker = bge.model
        
        self.topk = topk

    def score(self, query: str, texts: List[str]) -> List[float]:
        """Score query-text pairs."""
        pairs = [[query, text] for text in texts]
        with torch.no_grad():
            inputs = self.tokenizer(pairs, padding=True, truncation=True, return_tensors='pt', max_length=512)
            inputs = {k: v.to(self.reranker.device) for k, v in inputs.items()}
            scores = self.reranker(**inputs, return_dict=True).logits.view(-1,).float()
        return scores.cpu().tolist()

class WikidataLinker:
    """
        Entity Linking to Wikidata 
    """
    def __init__(self, strict_errors: bool = False):
        self.strict_errors = strict_errors
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': USER_AGENT,
            'Accept': 'application/json'
        })
        # self.sparql = SPARQLWrapper("https://query.wikidata.org/sparql")
        self.sparql = SPARQLWrapper(WIKIDATA_SPARQL_ENDPOINT)
        self.search_limit = 10
        self.top_k = 5
        self.use_reranker = True
        self.reranker_model = "BAAI/bge-reranker-large"

        if self.use_reranker:
            logger.info(f"Loading BGE reranker: {self.reranker_model}")
            self.reranker = CandidatesReranker()

    def _rerank_candidates(
        self,
        query:str,
        candidates: List[Dict[str, Any]]
    ):
        if not candidates:
            return candidates

        # Get descriptions (use label if no description)
        texts = [
            # c.get('description') or c.get('label', '') 
            f"{c.get('label', '')} {c.get('description', '')}" if c.get('description') else c.get('label', '')
            for c in candidates
        ]

        scores = self.reranker.score(query, texts)

        # Add scores and sort
        for i, candidate in enumerate(candidates):
            candidate['rerank_score'] = scores[i]
        
        # Sort by score descending
        sorted_candidates = sorted(candidates, key=lambda x: x['rerank_score'], reverse=True)
        
        return sorted_candidates[:self.top_k]


    def search_wikidata_api(
        self, 
        entity_name: str, 
        limit: Optional[int] = None
    ):
        params = {
            "action": "wbsearchentities",
            "format": "json",
            "language": "en",
            "search": entity_name,
            "limit": limit or self.search_limit
        }

        try:
            response = self.session.get(url=WIKIDATA_API_ENDPOINT,params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            candidates = []
            for item in data.get('search', []):
                candidates.append({
                    'id': item['id'],
                    'label': item.get('label', ''),
                    'description': item.get('description', ''),
                    'url': item.get('concepturi', '')
                })
            
            # Cache results
            # self.cache.set_entity_candidates(entity_name, candidates)
            # time.sleep(0.1)
            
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
                        'url': f"https://www.wikidata.org/wiki/{qid}"
                    })
            except Exception as e:
                if self.strict_errors:
                    raise
                logger.warning(f"wbgetentities failed for batch starting at {i}: {e}")
                continue
        return all_candidates
    
    def search_sparql(
        self,
        entity_name: str,
        entity_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Search using Wikidata SPARQL endpoint.
        
        Args:
            entity_name: Name to search
            entity_type: Type filter (e.g., "human", "organization", "place")
        
        Returns:
            List of matching entities
        """
        # Map common types to Wikidata classes
        type_mapping = {
            "PERSON": "Q5",             # human (con người)
            "ORG": "Q43229",            # organization (tổ chức, bao gồm cả công ty, đảng phái...)
            "ORGANIZATION": "Q43229", 
            "LOC": "Q2221906",          # geographic location (thực thể địa lý chung: núi, sông, vùng...)
            "LOCATION": "Q2221906",
            "CITY": "Q515",             # city (thành phố)
            "COUNTRY": "Q6256",         # country (quốc gia)
        }
        
        if entity_type is None:
            wikidata_type = None
        else:
            wikidata_type = type_mapping.get(entity_type.upper())
        
        # SPARQL query
        if wikidata_type:
            query = f"""
            SELECT ?item ?itemLabel ?description WHERE {{
                ?item rdfs:label "{entity_name}"@en.
                ?item wdt:P31/wdt:P279* wd:{wikidata_type}.
                OPTIONAL {{ ?item schema:description ?description FILTER(LANG(?description) = "en") }}
                SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
            }}
            LIMIT {self.search_limit}
            """
        else:
            query = f"""
            SELECT ?item ?itemLabel ?description WHERE {{
                ?item rdfs:label "{entity_name}"@en.
                OPTIONAL {{ ?item schema:description ?description FILTER(LANG(?description) = "en") }}
                SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
            }}
            LIMIT {self.search_limit}
            """
        
        headers = {"Accept": "application/sparql-results+json"}
        # response = requests.get(
        #     url = WIKIDATA_SPARQL_ENDPOINT,
        #     params={"query": query},
        #     headers=headers,
        #     # timeout=self.timeout
        # )
        response = self.session.get(
            url = WIKIDATA_SPARQL_ENDPOINT,
            params={"query": query},
            headers=headers,
            # timeout=self.timeout
        )
        response.raise_for_status()
        data = response.json()
        
        results = []
        for binding in data.get("results", {}).get("bindings", []):
            results.append({
                "id": binding["item"]["value"].split("/")[-1],
                "label": binding["itemLabel"]["value"],
                "description": binding.get("description", {}).get("value", ""),
                "url": binding["item"]["value"]
            })
        
        return results        
    
    def link(
        self,
        entity: Dict[str, Any],
        question: str,
        use_sparql: bool = False
    ):
    # ) -> Dict[str, Any]:
        """
        Link single entity to Wikidata.
        
        Args:
            entity: Dict with "text" and "label" keys
            use_sparql: Use SPARQL instead of API
        
        Returns:
            Entity dict with Wikidata info added
        """
        entity_name = entity["text"]
        entity_label = entity.get("label", "")
        
        # Search
        if use_sparql:
            candidates = self.search_sparql(entity_name, entity_label)
        else:
            candidates = self.search_wikidata_api(entity_name)

        candidates = self._rerank_candidates(question, candidates)
        
        # # Build result
        # if candidates:
        #     best = candidates[0]
        #     result = {
        #         "wikidata_id": best["id"],
        #         "wikidata_label": best["label"],
        #         "wikidata_url": best["url"],
        #         "wikidata_description": best["description"],
        #         "linked": True
        #     }
        # else:
        #     result = {
        #         "wikidata_id": None,
        #         "wikidata_label": None,
        #         "wikidata_url": None,
        #         "wikidata_description": None,
        #         "linked": False
        #     }
        # 
        # return {**entity, **result}
        return candidates
    
    def link_batch(
        self,
        entities: List[Dict[str, Any]],
        questions: str,
        use_sparql: bool = False
    ) -> List[Dict[str, Any]]:
        """
        Link multiple entities to Wikidata.
        
        Args:
            entities: List of entities from NER
            use_sparql: Use SPARQL instead of API
        
        Returns:
            List of entities with Wikidata links
        """
        linked = []
        for entity in entities:
            linked_entity = self.link(entity, questions, use_sparql=use_sparql)
            linked.append(linked_entity)
        
        logger.info(f"Linked {len(entities)} entities to Wikidata")
        return linked

    def link2(
        self,
        entity,
        question: str,
    ):
    # ) -> Dict[str, Any]:
        """
        Link single entity to Wikidata.
        
        Args:
            entity: Dict with "text" and "label" keys
            use_sparql: Use SPARQL instead of API
        
        Returns:
            Entity dict with Wikidata info added
        """
        candidates = self.search_mediawiki(entity)
        # candidates = self.search_wikidata_api(entity)

        # # MediaWiki search fallback
        # if not candidates:
        #     candidates = self.search_mediawiki(entity)

        candidates = self._rerank_candidates(question, candidates)
        
        return candidates
    
    def link2_batch(
        self,
        entities,
        question: str,
    ) -> List[Dict[str, Any]]:
        """
        Link multiple entities to Wikidata.
        
        Args:
            entities: List of entities from NER
            use_sparql: Use SPARQL instead of API
        
        Returns:
            List of entities with Wikidata links
        """
        linked = []
        for entity in entities:
            linked_entity = self.link2(entity, question)
            linked.append(linked_entity)
        
        logger.info(f"Linked {len(entities)} entities to Wikidata")
        return linked



if __name__ == "__main__":
    linker = WikidataLinker()
    # sparql_results = linker.search_sparql("Steve Jobs", "PERSON")

    # sparql_results = linker.search_sparql("Steve Jobs")
    # for res in sparql_results:
    #     print(f" - {res['id']}: {res['label']} ({res['description']})")

    # wikidata_results = linker.search_wikidata_api("Steve Jobs")
    # for res in wikidata_results:
    #     print(f" - {res['id']}: {res['label']} ({res['description']})")
    #
    # print("use reranker:")
    # question =  "Apple founded in Cupertino by Steve Jobs"
    # # entities = [{'start': 0, 'end': 5, 'text': 'Apple', 'label': 'organization', 'score': 0.984531819820404}, {'start': 17, 'end': 26, 'text': 'Cupertino', 'label': 'location', 'score': 0.9880512952804565}, {'start': 30, 'end': 40, 'text': 'Steve Jobs', 'label': 'person', 'score': 0.9926948547363281}]
    # entities = [{'start': 30, 'end': 40, 'text': 'Steve Jobs', 'label': 'person', 'score': 0.9926948547363281}]
    # candidates = linker.link_batch(entities, question)
    # print(candidates)

    # test link2
    print("use reranker:")
    # question =  "which company is founded later, samsung or sony?"
    # entities = ['Samsung', 'Sony']
    # question = "how many official languages does the united states of america have?"
    # entities = ['united states of america', 'United States', 'USA', 'US']
    question = "When was the first album of the American band Typhoon released?"
    entities = ['Typhoon', 'American band Typhoon']

    for en in entities:
        print(en)
        candidates = linker.link2(en, question)
        for cand in candidates:
            print(cand)
    # candidates = linker.link2_batch(entities, question)
    # for cand in candidates:
    #     print(cand)


    # entities = [{'start': 0, 'end': 5, 'text': 'Apple', 'label': 'organization', 'score': 0.984531819820404}, {'start': 17, 'end': 26, 'text': 'Cupertino', 'label': 'location', 'score': 0.9880512952804565}, {'start': 30, 'end': 40, 'text': 'Steve Jobs', 'label': 'person', 'score': 0.9926948547363281}]
    # linked = linker.link_batch(entities)
    #
    # for ent in linked:
    #     print(f"{ent['text']} ({ent['label']})")
    #     if ent['linked']:
    #         print(f"  → {ent['wikidata_label']} ({ent['wikidata_id']})")
    #         print(f"  → {ent['wikidata_url']}")
    #     print()

