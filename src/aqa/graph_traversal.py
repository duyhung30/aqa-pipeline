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

    def one_hop_expand(self, source_node: str):
        """
        Expand the source nodes to their one-hop neighbors.
        """
        query = f"""
        SELECT ?neighbor WHERE {{
          # Sử dụng tiền tố 'wdt:' cho predicate để lấy link trực tiếp
          wd:{source_node} ?pDirect ?neighbor .
          
          # Lọc để chỉ lấy các thực thể Q
          FILTER(isIRI(?neighbor) && STRSTARTS(STR(?neighbor), "http://www.wikidata.org/entity/Q"))
        }}
        # LIMIT 5
        """
        try:
            bindings = self._execute_query(query)

            # Xử lý chuỗi để chỉ lấy phần Q-ID ở cuối URL
            entity_ids = []
            for item in bindings:
                uri = item["neighbor"]["value"]
                # Cắt chuỗi bởi '/' và lấy phần tử cuối cùng
                q_id = uri.split("/")[-1]
                entity_ids.append(q_id)
                
            return entity_ids
            # return neighbors["results"]["bindings"]
        except Exception as e:
            if self.strict_errors or (isinstance(e, HTTPError) and e.code == 429):
                raise
            print(f"Lỗi khi truy vấn Wikidata: {e}")
            return []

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
        """Fetch outgoing claims via wbgetentities, in batches of at most 50 IDs.

        Return ("Label [QID]", "property label", "Label [QID]" or literal),
        ready for TripletVerbalizer. source_label is a fallback for a single QID;
        source_labels supplies fallback labels by QID for a batch.
        Include both normal and preferred statements.
        Skip EntitySchema/deprecated/no-value/unknown-value claims, qualifiers and references.
        Times remain ISO strings; quantities include units; coordinates are lat, lon.
        Use Wikidata language fallback (including mul) for missing English labels,
        then source_label or IDs. This API cannot find incoming edges.
        """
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
                        # Keep normal claims even when this property has preferred claims.
                        # rank = "preferred" if any(
                        #     statement.get("rank") == "preferred" for statement in statements
                        # ) else "normal"
                        for statement in statements:
                            snak = statement.get("mainsnak", {})
                            # if statement.get("rank", "normal") != rank:
                            #     continue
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
        """Find incoming item claims via backlinks, wbgetentities and main-value filtering.

        Return ("source label [QID]", "property label", "target label [QID]").
        source_node contains the target QID(s); source_label is a fallback for one target.
        source_labels supplies fallback labels by QID for a batch.
        Follow all backlinks pages and include both normal and preferred statements.
        Qualifier/reference-only links are excluded. Fetch English labels with language
        fallback, then use source_label or IDs. Many backlinks can require many requests.
        """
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
                        # Keep normal claims even when this property has preferred claims.
                        # rank = "preferred" if any(
                        #     statement.get("rank") == "preferred" for statement in statements
                        # ) else "normal"
                        for statement in statements:
                            snak = statement.get("mainsnak", {})
                            # if statement.get("rank", "normal") != rank:
                            #     continue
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
        # if is_valid_qid(source_node):
        #     return []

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
        
        # try:
        #     self.sparql.setQuery(query)
        #     self.sparql.setReturnFormat(JSON)
        #     results = self.sparql.query().convert()
        #     
        #     triplets = []
        #     for result in results["results"]["bindings"]:
        #         # Rút trích giá trị (value) của từng nhãn
        #         sub_qid = result.get("subject", {}).get("value", "").split("/")[-1]
        #         rel_qid = result.get("property", {}).get("value", "").split("/")[-1]
        #         obj_qid = result.get("object", {}).get("value", "").split("/")[-1]


        #         sub_label = result.get("subjectLabel", {}).get("value", "Unknown")
        #         rel_label = result.get("propertyLabel", {}).get("value", "Unknown")
        #         obj_label = result.get("objectLabel", {}).get("value", "Unknown")

        #         # incase the sub_label is not showing up
        #         if (sub_label == sub_qid) and source_label:
        #             sub_label = source_label
        #         sub = f"{sub_label} [{sub_qid}]"
        #         rel = rel_label
        #         if is_valid_qid(obj_qid):
        #             obj = f"{obj_label} [{obj_qid}]"
        #         else:
        #             obj = obj_label
        #         
        #         # Đóng gói thành một triplet (tuple)
        #         triplet = (sub, rel, obj)
        #         triplets.append(triplet)
        #         # triplets.append(((sub_qid, rel_qid, obj_qid), (sub_label, rel_label, obj_label)))
        #         
        #     return triplets
    
        # except Exception as e:
        #     print(f"Lỗi khi truy vấn Wikidata: {e}")
        #     return []

    
    def multi_hop_triplets(self, source_node, hop = 2):
        # loop = 1
        # all_triplets = []
        # while loop < hop:
        #     triplets = self.one_hop_triplets(source_node)
        #     all_triplets.extend(triplets)
        #
        #     target_nodes = self.one_hop_expand(source_node)
        #     for node in target_nodes:
        #         triplets = self.one_hop_triplets(node)
        #         all_triplets.extend(triplets)
        #         # all_triplets += triplets
        #
        #     loop += 1
        #
        # return list(set(all_triplets))

        current_nodes = [source_node]
        all_triplets = []
        
        # Vòng lặp cho từng Hop
        for current_hop in range(hop):
            print(f"--- Đang xử lý Hop {current_hop + 1}/{hop} với {len(current_nodes)} nodes ---")
            next_hop_nodes = []
            
            for index, node in enumerate(current_nodes):
                print(f"  > Đang truy vấn node {index + 1}/{len(current_nodes)}: {node}")
                
                # 1. Lấy triplets của node hiện tại
                triplets = self.one_hop_triplets(node)
                all_triplets.extend(triplets)
                
                # Nghỉ 0.5s giữa các lần gọi API để không bị Wikidata chặn (Rate limit)
                # time.sleep(0.5) 
                
                # 2. Tìm neighbor để chuẩn bị cho hop tiếp theo (nếu chưa phải hop cuối)
                if current_hop < hop - 1:
                    neighbors = self.one_hop_expand(node)
                    next_hop_nodes.extend(neighbors)
                    
                    # Cũng nghỉ 0.5s sau khi lấy neighbor
                    # time.sleep(0.5)
            
            current_nodes = list(set(next_hop_nodes))

        return list(set(all_triplets))


        
if __name__ == "__main__":
    graph_traversal = GraphTraversal()
    # neighbors = graph_traversal.one_hop_expand("Q472096")
    # triplets_nolabel = graph_traversal.one_hop_triplets_outgoing("Q42")
    # print(triplets_nolabel)
    # list_qid = ["Q142", "Q472096", "Q171363", "Q12343940", "Q12340980", "Q136323673", "Q20718", "Q264059", "Q18941713", "Q20716", "Q6014034", "Q41187", "Q732503", "Q18594"]

    list_qid = ["Q42"]
    triplets = graph_traversal.one_hop_triplets_api_outgoing(list_qid)
    # triplets = graph_traversal.one_hop_triplets_api_incoming(list_qid)
    for triplet in triplets:
        print(triplet)

    # for qid in list_qid:
    #     triplets_nolabel = graph_traversal.one_hop_triplets_outgoing(qid)
    #     print(qid)
    #     print(triplets_nolabel)
    #     print("_"*20)

    # triplets_nolabel = graph_traversal.one_hop_triplets_outgoing("Q142")
    # hop2_triplets = graph_traversal.multi_hop_triplets("Q472096", hop=2)
    # print(neighbors)
    # print(triplets_nolabel)

    # print("_"*20)
    # print("Triplets with label")
    #
    # triplets_label = graph_traversal.one_hop_triplets("Q171363", "Viggo Mortensen")
    # print(triplets_label)
    # print(hop2_triplets)
    # print(len(hop2_triplets))
