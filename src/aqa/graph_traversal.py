import logging
import requests
from urllib.error import HTTPError
from src.config import USER_AGENT, WIKIDATA_API_ENDPOINT
from src.utils.sparql_wiki import sparql, execute_query
from src.utils.tools import is_valid_qid

logger = logging.getLogger(__name__)

class GraphTraversal:
    def __init__(self, strict_errors: bool = False):
        self.sparql = sparql
        self.strict_errors = strict_errors

    def _execute_query(self, query: str, timeout: int = 60):
        """Helper method to execute SPARQL query with error handling."""
        try:
            return execute_query(self.sparql, query, timeout)
        except Exception as e:
            logger.warning(f"Query failed: {e}")
            raise

    def _parse_triplets(self, bindings: list, source_node: str, source_label: str | None):
        """Parse SPARQL results into triplets format."""
        triplets = []
        for result in bindings:
            sub_qid = result.get("subject", {}).get("value", "").split("/")[-1]
            rel_qid = result.get("property", {}).get("value", "").split("/")[-1]
            obj_qid = result.get("object", {}).get("value", "").split("/")[-1]
            
            sub_label = result.get("subjectLabel", {}).get("value", "Unknown")
            rel_label = result.get("propertyLabel", {}).get("value", "Unknown")
            obj_label = result.get("objectLabel", {}).get("value", "Unknown")
            
            # incase the sub_label is not showing up
            if (sub_label == sub_qid) and source_label and (source_node == sub_qid):
                sub_label = source_label
            sub = f"{sub_label} [{sub_qid}]"
            rel = rel_label
            if is_valid_qid(obj_qid):
                obj = f"{obj_label} [{obj_qid}]"
            else:
                obj = obj_label
            
            # Đóng gói thành một triplet (tuple)
            triplet = (sub, rel, obj)
            triplets.append(triplet)
            # triplets.append(((sub_qid, rel_qid, obj_qid), (sub_label, rel_label, obj_label)))
            
        return triplets

    def retrieve(self, entity_id: str):
        pass

    def _fetch_entities_api(self, session, ids, props):
        """Fetch entity data in batches of at most 50 IDs."""
        entities = {}
        for start in range(0, len(ids), 50):
            response = session.get(
                WIKIDATA_API_ENDPOINT,
                params={
                    "action": "wbgetentities",
                    "ids": "|".join(ids[start:start + 50]),
                    "props": props,
                    "languages": "en",
                    "languagefallback": 1,
                    "format": "json",
                },
                timeout=60,
            )
            response.raise_for_status()
            data = response.json()
            if "error" in data:
                raise RuntimeError(f"wbgetentities failed: {data['error']}")
            entities.update(data["entities"])
        return entities

    def one_hop_triplets_api(
        self, source_node: str | list[str], source_label: str | None = None,
        *, source_labels: dict[str, str | None] | None = None,
    ) -> list[tuple[str, str, str]]:
        """Return outgoing then incoming triplets, preserving direction and removing duplicates.

        Label fallbacks and error handling follow the directional methods: in
        non-strict mode, one failed direction can still leave the other's results.
        HTTP 429 and strict-mode errors propagate. Incoming backlinks may be costly.
        """
        outgoing = self.one_hop_triplets_api_outgoing(
            source_node, source_label, source_labels=source_labels,
        )
        incoming = self.one_hop_triplets_api_incoming(
            source_node, source_label, source_labels=source_labels,
        )
        return list(dict.fromkeys(outgoing + incoming))

    def one_hop_triplets_api_outgoing(
        self, source_node: str | list[str], source_label: str | None = None,
        *, source_labels: dict[str, str | None] | None = None,
    ) -> list[tuple[str, str, str]]:
        """Fetch outgoing claims via wbgetentities, in batches of at most 50 IDs."""
        qids = [source_node] if isinstance(source_node, str) else list(source_node)
        if any(not is_valid_qid(qid) for qid in qids):
            raise ValueError("source_node must contain Wikidata QIDs, e.g. Q42")
        qids = list(dict.fromkeys(qid.strip() for qid in qids))
        if source_label is not None and len(qids) != 1:
            raise ValueError("source_label requires a single source QID")
        if not qids:
            return []

        try:
            with requests.Session() as session:
                session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

                entities = self._fetch_entities_api(session, qids, "labels|claims")
                snaks = []
                label_ids = set()
                for qid in qids:
                    claims = entities.get(qid, {}).get("claims") or {}
                    for prop, statements in claims.items():
                        for statement in statements:
                            snak = statement.get("mainsnak", {})
                            if (
                                statement.get("rank", "normal") not in ("normal", "preferred")
                                or snak.get("snaktype") != "value"
                            ):
                                continue
                            value = snak["datavalue"]
                            # EntitySchema values cannot be resolved through wbgetentities.
                            if snak.get("datatype") == "entity-schema" or (
                                value["type"] == "wikibase-entityid"
                                and value["value"].get("entity-type") == "entity-schema"
                            ):
                                logger.warning("Skipping EntitySchema claim: source=%s, property=%s", qid, prop)
                                continue
                            snaks.append((qid, prop, value))
                            label_ids.add(prop)
                            if value["type"] == "wikibase-entityid":
                                label_ids.add(value["value"]["id"])
                            elif value["type"] == "quantity":
                                unit = value["value"]["unit"].rsplit("/", 1)[-1]
                                if is_valid_qid(unit):
                                    label_ids.add(unit)

                entities.update(self._fetch_entities_api(session, sorted(label_ids - entities.keys()), "labels"))
                labels = {
                    eid: (entity.get("labels") or {}).get("en", {}).get("value") or eid
                    for eid, entity in entities.items()
                }
                if source_label and labels.get(qids[0], qids[0]) == qids[0]:
                    labels[qids[0]] = source_label
                for qid in qids:
                    fallback = (source_labels or {}).get(qid)
                    if fallback and labels.get(qid, qid) == qid:
                        labels[qid] = fallback

                def format_entity(eid):
                    return f"{labels.get(eid, eid)} [{eid}]"

                triplets = []
                for qid, prop, datavalue in snaks:
                    value = datavalue["value"]
                    value_type = datavalue["type"]
                    if value_type == "wikibase-entityid":
                        obj = format_entity(value["id"])
                    elif value_type == "time":
                        obj = value["time"].lstrip("+")
                    elif value_type == "quantity":
                        obj = value["amount"].lstrip("+")
                        unit = value["unit"].rsplit("/", 1)[-1]
                        if unit != "1":
                            obj += f" {format_entity(unit)}" if is_valid_qid(unit) else f" {value['unit']}"
                    elif value_type == "monolingualtext":
                        obj = value["text"]
                    elif value_type == "globecoordinate":
                        obj = f"{value['latitude']}, {value['longitude']}"
                    elif value_type == "string":
                        obj = value
                    else:
                        logger.warning("Skipping unsupported Wikidata value type: %s", value_type)
                        continue
                    triplets.append((format_entity(qid), labels.get(prop, prop), obj))
                return list(dict.fromkeys(triplets))
        except Exception as e:
            if self.strict_errors or (
                isinstance(e, requests.HTTPError)
                and e.response is not None and e.response.status_code == 429
            ):
                raise
            logger.warning("wbgetentities triplets failed: %s", e)
            return []

    def one_hop_triplets_api_incoming(
        self, source_node: str | list[str], source_label: str | None = None,
        *, source_labels: dict[str, str | None] | None = None,
    ) -> list[tuple[str, str, str]]:
        """Find incoming item claims via backlinks, wbgetentities and main-value filtering."""
        qids = [source_node] if isinstance(source_node, str) else list(source_node)
        if any(not is_valid_qid(qid) for qid in qids):
            raise ValueError("source_node must contain Wikidata QIDs, e.g. Q42")
        qids = list(dict.fromkeys(qid.strip() for qid in qids))
        if source_label is not None and len(qids) != 1:
            raise ValueError("source_label requires a single source QID")
        if not qids:
            return []

        try:
            with requests.Session() as session:
                session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
                source_ids = []
                for qid in qids:
                    params = {
                        "action": "query",
                        "list": "backlinks",
                        "bltitle": qid,
                        "blnamespace": 0,
                        "blfilterredir": "nonredirects",
                        "bllimit": 500,
                        "format": "json",
                    }
                    while True:
                        response = session.get(WIKIDATA_API_ENDPOINT, params=params.copy(), timeout=60)
                        response.raise_for_status()
                        data = response.json()
                        if "error" in data:
                            raise RuntimeError(f"backlinks failed: {data['error']}")
                        source_ids.extend(
                            item["title"] for item in data["query"]["backlinks"]
                            if is_valid_qid(item.get("title"))
                        )
                        if not data.get("continue"):
                            break
                        params.update(data["continue"])

                source_ids = list(dict.fromkeys(source_ids))
                entities = self._fetch_entities_api(session, source_ids, "labels|claims")
                targets = set(qids)
                edges = []
                label_ids = set()
                for qid in source_ids:
                    claims = entities.get(qid, {}).get("claims") or {}
                    for prop, statements in claims.items():
                        for statement in statements:
                            snak = statement.get("mainsnak", {})
                            if (
                                statement.get("rank", "normal") not in ("normal", "preferred")
                                or snak.get("snaktype") != "value"
                            ):
                                continue
                            datavalue = snak["datavalue"]
                            if datavalue["type"] != "wikibase-entityid":
                                continue
                            target = datavalue["value"]["id"]
                            if target in targets:
                                edges.append((qid, prop, target))
                                label_ids.update((prop, target))

                entities.update(self._fetch_entities_api(session, sorted(label_ids - entities.keys()), "labels"))
                labels = {
                    eid: (entity.get("labels") or {}).get("en", {}).get("value") or eid
                    for eid, entity in entities.items()
                }
                if source_label and labels.get(qids[0], qids[0]) == qids[0]:
                    labels[qids[0]] = source_label
                for qid in qids:
                    fallback = (source_labels or {}).get(qid)
                    if fallback and labels.get(qid, qid) == qid:
                        labels[qid] = fallback
                return list(dict.fromkeys(
                    (f"{labels.get(qid, qid)} [{qid}]", labels.get(prop, prop),
                     f"{labels.get(target, target)} [{target}]")
                    for qid, prop, target in edges
                ))
        except Exception as e:
            if self.strict_errors or (
                isinstance(e, requests.HTTPError)
                and e.response is not None and e.response.status_code == 429
            ):
                raise
            logger.warning("Incoming API triplets failed: %s", e)
            return []

    def one_hop_triplets_outgoing(self, source_node:str, source_label: str | None = None):
        query = f"""
        SELECT ?subject ?subjectLabel ?property ?propertyLabel ?object ?objectLabel WHERE {{
          # Chỉ cần VALUES là đủ để gán ID
          VALUES ?entity {{ wd:{source_node} }}
          
          {{
            # Outgoing: Thực thể của bạn làm Chủ ngữ
            ?entity ?p ?neighbor .
            BIND(?entity AS ?subject)
            BIND(?neighbor AS ?object)
          }}
          
          FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))
          BIND(IRI(REPLACE(STR(?p), "http://www.wikidata.org/prop/direct/", "http://www.wikidata.org/entity/")) AS ?property)
          
          SERVICE wikibase:label {{ 
            bd:serviceParam wikibase:language "en,vi".
          }}
        }}
        """
        try:
            bindings = self._execute_query(query=query, timeout=60)
            return self._parse_triplets(bindings, source_node, source_label)
        except Exception as e:
            if self.strict_errors or (isinstance(e, HTTPError) and e.code == 429):
                raise
            logger.warning(f"Outgoing query failed: {e}")
            return []



    def one_hop_triplets(self, source_node:str, source_label: str | None = None, use_fallback: bool = True):
        # Đưa entity_id vào câu truy vấn bằng f-string
        query = f"""
        SELECT ?subject ?subjectLabel ?property ?propertyLabel ?object ?objectLabel WHERE {{
          # Chỉ cần VALUES là đủ để gán ID
          VALUES ?entity {{ wd:{source_node} }}
          
          {{
            # Outgoing: Thực thể của bạn làm Chủ ngữ
            ?entity ?p ?neighbor .
            BIND(?entity AS ?subject)
            BIND(?neighbor AS ?object)
          }}
          UNION
          {{
            # Incoming: Thực thể của bạn làm Tân ngữ
            ?neighbor ?p ?entity .
            BIND(?neighbor AS ?subject)
            BIND(?entity AS ?object)
          }}
          
          FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))
          BIND(IRI(REPLACE(STR(?p), "http://www.wikidata.org/prop/direct/", "http://www.wikidata.org/entity/")) AS ?property)
          
          SERVICE wikibase:label {{ 
            bd:serviceParam wikibase:language "en,vi".
          }}
        }}
        """

        try:
            # Attempt 1: Full query
            logger.info(f"Attempt 1: Querying full triplets for {source_node}")
            bindings = self._execute_query(query=query, timeout=60)
            results = self._parse_triplets(bindings, source_node, source_label)
            logger.info(f"✓ Success: Got {len(results)} triplets")
            return results
            
        except Exception as e:
            if isinstance(e, HTTPError) and e.code == 429:
                raise
            logger.warning(f"Full query failed for {source_node}: {e}")
            
            if not use_fallback:
                if self.strict_errors:
                    raise
                return []
            
            # Attempt 2: Fallback to outgoing only
            try:
                logger.info(f"Attempt 2: Fallback to outgoing only for {source_node}")
                results = self.one_hop_triplets_outgoing(source_node, source_label)
                logger.info(f"✓ Fallback success: Got {len(results)} outgoing triplets")
                return results
                
            except Exception as e2:
                if self.strict_errors or (isinstance(e2, HTTPError) and e2.code == 429):
                    raise
                logger.warning(f"Outgoing query also failed: {e2}")
                return []


if __name__ == "__main__":
    graph_traversal = GraphTraversal()
    list_qid = ["Q42"]
    triplets = graph_traversal.one_hop_triplets_api_outgoing(list_qid)
    for triplet in triplets:
        print(triplet)
