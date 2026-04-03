import uuid
from SPARQLWrapper import SPARQLWrapper, SPARQLExceptions, JSON
from src.config import WIKIDATA_SPARQL_ENDPOINT

agent_id = uuid.uuid4()

# sparql = SPARQLWrapper("https://query.wikidata.org/sparql", agent=f"tree-of-traversal sparql agent: {agent_id}")
sparql = SPARQLWrapper(WIKIDATA_SPARQL_ENDPOINT)
# sparql.setReturnFormat(JSON)
