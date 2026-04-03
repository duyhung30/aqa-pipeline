# import requests
# from src.config import WIKIDATA_API_ENDPOINT
#
# def search_entities(entity_name: str):
#     params = {
#         "action": "wbsearchentities",
#         "format": "json",
#         "language": "en",
#         "search": entity_name,
#         # "limit": 1
#     }
#
#     headers = {
#         "User-Agent": "MyThesisBot/1.0 (contact@example.com) httpx/0.27.0"
#     }
#
#     response = requests.get(WIKIDATA_API_ENDPOINT, params=params, headers=headers)
#     if response.status_code == 200:
#         data = response.json()
#         if 'search' in data and len(data['search']) > 0:
#             # return data['search'][0]
#             return [
#                 {"id": d["id"], "label": d.get("label", ""), "description": d.get("description", "")}
#                 for d in data['search']
#             ]
#     return None
#
#
"""Wikidata KG Service for entity search and graph traversal."""
import requests
import time
from typing import List, Dict, Optional, Tuple, Any
from urllib.parse import quote

from src.config import WIKIDATA_SPARQL_ENDPOINT, WIKIDATA_API_ENDPOINT, USER_AGENT
from src.cache.store import get_cache
from SPARQLWrapper import SPARQLWrapper, JSON

class WikidataService:
    """Service for Wikidata operations."""
    def __init__(self):
        self.cache = get_cache()
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': USER_AGENT,
            'Accept': 'application/json'
        })
        self.search_limit = 10
        self.sparql = SPARQLWrapper("https://query.wikidata.org/sparql")

    
    def search_entities(
            self, 
            entity_name: str, 
            limit: int = 10
    ) -> List[Dict]:
        """Search Wikidata for entities by name. Returns candidates."""
        # Check cache first
        cached = self.cache.get_entity_candidates(entity_name)
        if cached is not None:
            return cached
        
        params = {
            "action": "wbsearchentities",
            "format": "json",
            "language": "en",
            "search": entity_name,
            # "limit": 1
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
            self.cache.set_entity_candidates(entity_name, candidates)
            time.sleep(0.1)  # Be nice to API
            
            return candidates
            
        except Exception as e:
            print(f"Error searching entity '{entity_name}': {e}")
            return []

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


    def get_kg_triplets(self, entity_id):
        # Đưa entity_id vào câu truy vấn bằng f-string
        query = f"""
        SELECT ?entityLabel ?pLabel ?neighborLabel WHERE {{
          BIND(wd:{entity_id} AS ?entity)
          ?entity ?p ?neighbor .
          
          FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))
          FILTER(isIRI(?neighbor) && STRSTARTS(STR(?neighbor), "http://www.wikidata.org/entity/Q"))
          
          BIND(IRI(REPLACE(STR(?p), "http://www.wikidata.org/prop/direct/", "http://www.wikidata.org/entity/")) AS ?propEntity)
          
          SERVICE wikibase:label {{ 
            bd:serviceParam wikibase:language "en,vi".
            ?entity rdfs:label ?entityLabel .
            ?propEntity rdfs:label ?pLabel .
            ?neighbor rdfs:label ?neighborLabel .
          }}
        }}
        # LIMIT 100
        """
        
        try:
            self.sparql.setQuery(query)
            self.sparql.setReturnFormat(JSON)
            results = self.sparql.query().convert()
            
            triplets = []
            for result in results["results"]["bindings"]:
                # Rút trích giá trị (value) của từng nhãn
                sub = result.get("entityLabel", {}).get("value", "Unknown")
                rel = result.get("pLabel", {}).get("value", "Unknown")
                obj = result.get("neighborLabel", {}).get("value", "Unknown")
                
                # Đóng gói thành một triplet (tuple)
                triplet = (sub, rel, obj)
                triplets.append(triplet)
                
            return triplets
    
        except Exception as e:
            print(f"Lỗi khi truy vấn Wikidata: {e}")
            return []



