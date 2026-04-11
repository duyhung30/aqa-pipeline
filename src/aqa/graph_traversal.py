import time
from src.config import WIKIDATA_SPARQL_ENDPOINT, WIKIDATA_API_ENDPOINT, USER_AGENT
from SPARQLWrapper import SPARQLWrapper, JSON

class GraphTraversal:
    def __init__(self):
        self.sparql = SPARQLWrapper(WIKIDATA_SPARQL_ENDPOINT)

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
            self.sparql.setQuery(query)
            self.sparql.setReturnFormat(JSON)
            response = self.sparql.query().convert()
            bindings = response["results"]["bindings"]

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
            print(f"Lỗi khi truy vấn Wikidata: {e}")
            return []

    def one_hop_triplets(self, source_node:str, source_label: str | None = None):
        # Đưa entity_id vào câu truy vấn bằng f-string
        query = f"""
        SELECT ?entity ?entityLabel ?p ?pLabel ?neighbor ?neighborLabel WHERE {{
          BIND(wd:{source_node} AS ?entity)
          ?entity ?p ?neighbor .
          
          FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))
          FILTER(isIRI(?neighbor) && STRSTARTS(STR(?neighbor), "http://www.wikidata.org/entity/Q"))
          
          BIND(IRI(REPLACE(STR(?p), "http://www.wikidata.org/prop/direct/", "http://www.wikidata.org/entity/")) AS ?propEntity)
          
          SERVICE wikibase:label {{ 
            bd:serviceParam wikibase:language "en,vi".
            # ?entity rdfs:label ?entityLabel .
            # ?propEntity rdfs:label ?pLabel .
            # ?neighbor rdfs:label ?neighborLabel .
          }}
        }}
        # LIMIT 100
        # LIMIT 5
        """
        
        try:
            self.sparql.setQuery(query)
            self.sparql.setReturnFormat(JSON)
            results = self.sparql.query().convert()
            
            triplets = []
            for result in results["results"]["bindings"]:
                # Rút trích giá trị (value) của từng nhãn
                sub_qid = result.get("entity", {}).get("value", "").split("/")[-1]
                rel_qid = result.get("p", {}).get("value", "").split("/")[-1]
                obj_qid = result.get("neighbor", {}).get("value", "").split("/")[-1]


                sub_label = result.get("entityLabel", {}).get("value", "Unknown")
                rel_label = result.get("pLabel", {}).get("value", "Unknown")
                obj_label = result.get("neighborLabel", {}).get("value", "Unknown")

                # incase the sub_label is not showing up
                if (sub_label == sub_qid) and source_label:
                    sub_label = source_label
                sub = sub_label + f" [{sub_qid}]"
                rel = rel_label
                obj = obj_label + f" [{obj_qid}]"
                
                # Đóng gói thành một triplet (tuple)
                triplet = (sub, rel, obj)
                triplets.append(triplet)
                # triplets.append(((sub_qid, rel_qid, obj_qid), (sub_label, rel_label, obj_label)))
                
            return triplets
    
        except Exception as e:
            print(f"Lỗi khi truy vấn Wikidata: {e}")
            return []

    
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
    triplets_nolabel = graph_traversal.one_hop_triplets("Q171363")
    # hop2_triplets = graph_traversal.multi_hop_triplets("Q472096", hop=2)
    # print(neighbors)
    print(triplets_nolabel)

    print("_"*20)
    print("Triplets with label")

    triplets_label = graph_traversal.one_hop_triplets("Q171363", "Viggo Mortensen")
    print(triplets_label)
    # print(hop2_triplets)
    # print(len(hop2_triplets))



