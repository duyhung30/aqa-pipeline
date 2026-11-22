import re

from src.utils.tools import load_yaml, parse_response, parse_label_qid, parse_qid_label


def _batch_triplets(graph_traversal, entities_label):
    source_labels = {}
    for entity in entities_label:
        qid, label = parse_qid_label(entity)
        if not source_labels.get(qid):
            source_labels[qid] = label
    if not source_labels:
        return []
    qids = list(source_labels.keys())
    return graph_traversal.one_hop_triplets_api_outgoing(
    # return graph_traversal.one_hop_triplets_api(
        qids, source_labels=source_labels,
    )


class AgenticRetriever:
    def __init__(self, llm_generator, graph_traversal, graph_verbalizer, pruning_reranker=None, 
                 max_num_relations=5, max_num_entities=3, max_num_iterations=3, max_num_triplets=50):
    # def __init__(self, llm_generator=None, graph_traversal=None, graph_verbalizer=None, pruning_reranker=None, 
    #              max_num_relations=5, max_num_entities=3, max_num_iterations=3, max_num_triplets=50):
        """
        Initialize the AgenticRetriever.

        Args:
            llm_generator: Language model for generating responses
            graph_traversal: Component for traversing the graph
            graph_verbalizer: Component for converting graph elements to text
            pruning_reranker: Component for pruning and reranking results
            max_num_relations (int): Maximum number of relations to consider
            max_num_entities (int): Maximum number of entities to explore
            max_num_iterations (int): Maximum number of exploration iterations
            max_num_triplets (int): Maximum number of triplets to keep after pruning
        """
        self.llm_generator = llm_generator
        self.graph_traversal = graph_traversal
        self.graph_verbalizer = graph_verbalizer
        self.pruning_reranker = pruning_reranker
       

        self.max_num_relations = max_num_relations
        self.max_num_entities = max_num_entities
        self.max_num_iterations = max_num_iterations
        self.max_num_triplets = max_num_triplets


        self.prompt = load_yaml("../prompts/agent_prompts.yaml")

    def relation_search_prune(self, query, entities_label, max_num_relations=20):
        """
        Search and prune relations based on relevance to the query.
        
        Args:
            query: The search query
            entities: List of entities to search from
            max_num_relations: Maximum number of relations to return
            
        Returns:
            list: Pruned list of relevant relations
        """
        triplets = list(set(_batch_triplets(self.graph_traversal, entities_label)))

        if len(triplets) == 0:
            return []
        
        relations = set(self.graph_verbalizer.verbalize_relations(triplets))
        if len(relations) == 0:
            return []

        if self.pruning_reranker is not None:
            relations, scores, ids = self.pruning_reranker.rerank_input_with_query(
                query, list(relations), topk=max_num_relations, return_scores=True
            )
        return relations

    def retrieve(self, query: str, source_nodes_label, history_context=None):
        """
        Retrieve relevant information from the graph using an iterative exploration strategy.

        Args:
            query: The search query
            source_nodes: List of source nodes to start exploration from
            history_context: Previously retrieved context to build upon.
                If None, starts with an empty context.

        Returns:
            dict: Retrieved triplets, actual iteration count, stop reason and call statistics.
                early_stopped is true on finish, including the last iteration,
                or when exploration started and stopped before max_num_iterations.
        """
        new_entities_to_explore = source_nodes_label

        if history_context is None:
            history_context = []
        retrieved_triplets = []

        all_discovered_triplets = []

        iterations_detail = []
        llm_call_count = 0
        stop_reason = "max_iterations" if source_nodes_label else "no_source_nodes"

        # visited entity tracking
        visited_qids = set()
        visited_entities_list = []


        for iteration in range(self.max_num_iterations):
            if not new_entities_to_explore:
                stop_reason = "no_next_entity_to_explore" if iterations_detail else "no_source_nodes"
                break

            iter_detail = {
                "iteration": iteration + 1,
                "entities_explored": list(new_entities_to_explore.copy()),
                # "unique_relations": [],
                "relations_selected": [],
                "triplets_found_count": 0,
                "entities_selected": [],
                "new_entities_to_explore": [],
                "triplets_added": []
            }
            iterations_detail.append(iter_detail)

            # Get current batch of entities to explore
            entities_to_explore = new_entities_to_explore.copy()
            new_entities_to_explore = []

            for entity in entities_to_explore:
                qid, _ = parse_qid_label(entity)
                visited_qids.add(qid)
                visited_entities_list.append(entity)

            triplets = list(set(_batch_triplets(self.graph_traversal, entities_to_explore)))
            all_discovered_triplets.extend(triplets)
            iter_detail["triplets_found_count"] = len(triplets)

            if len(triplets) == 0:
                stop_reason = "no_triplets"
                break

            # Get and prune relevant relations
            # rels = self.relation_search_prune(query, entities_to_explore, max_num_relations=20)
            rels = list(set(self.graph_verbalizer.verbalize_relations(triplets)))

            # iter_detail["unique_relations"] = rels

            # Select top relations using LLM
            prompt = self.prompt["relation_selection_prompt"]
            prompt = prompt.format(
                question=query,
                entity="\n".join(entities_to_explore),
                relations=rels
            )
            response = self.llm_generator.generate(prompt)
            llm_call_count += 1

            # Parse selected relations
            top_rels = parse_response(response, r"<selected>(.*?)</selected>")
            if len(top_rels) == 0:
                top_rels = [rel.strip() for rel in response.split("\n")]
            else:
                top_rels = [rel.strip() for rel in top_rels]

            iter_detail["relations_selected"] = top_rels

            # Filter triplets based on selected relations
            current_entity_relations_list = []
            # for triplet in triplets:
            for triplet in triplets:
                if self.graph_verbalizer.verbalize_relations([triplet])[0] in top_rels:
                    current_entity_relations_list.append(triplet)

            if len(current_entity_relations_list) == 0:
                stop_reason = "no_selected_relations"
                break

            # Verbalize and prune triplets
            text_triplets = self.graph_verbalizer.verbalize_merge_triplets(current_entity_relations_list)
            if len(text_triplets) > self.max_num_triplets and self.pruning_reranker is not None:
                text_triplets, ids = self.pruning_reranker.rerank_input_with_query(
                    query, text_triplets, topk=self.max_num_triplets
                )

            # Add new context to history and track retrieved triplets
            for text_triplet in text_triplets:
                if text_triplet not in history_context:
                    history_context.append(text_triplet)
                    retrieved_triplets.append(text_triplet)
                    iter_detail["triplets_added"].append(text_triplet)

            # Select next entities to explore
            prompt = self.prompt["entity_selection_prompt"]
            prompt = prompt.format(
                question=query,
                graph_context="\n".join(history_context),
                visited_entities="\n".join(visited_entities_list)
            )
            response = self.llm_generator.generate(prompt)
            llm_call_count += 1

            entity_pattern = r"<next-entities>(.*?)</next-entities>"
            entities = [ent.strip() for ent in parse_response(response, entity_pattern) if ent.strip()]

            iter_detail["entities_selected"] = entities

            if not isinstance(response, str) or re.search(entity_pattern, response, flags=re.DOTALL) is None:
                stop_reason = "invalid_entity_response"
                break

            if len(entities) == 0:
                stop_reason = "no_next_entity_to_explore"
                break

            # Check for early finish condition
            if any(ent.upper() == "FINISH" for ent in entities):
                stop_reason = "finish" if len(entities) == 1 else "invalid_entity_response"
                break
            
            # Only explore QIDs present in the context actually sent to the LLM.
            allowed_qids = set(
                re.findall(r"\[(Q[0-9]+)\]", "\n".join(history_context))
            )
            new_entities_to_explore = []
            selected_qids = set()

            for entity in entities:
                # Accept "Entity Name [Q123]", "[Q123]" or "Q123".
                match = re.fullmatch(
                    r"(?:[^\[\]\r\n]+\s+)?\[(Q[0-9]+)\]|(Q[0-9]+)",
                    entity.strip(),
                )
                if match is None:
                    continue

                qid = match.group(1) or match.group(2)
                if (
                    qid not in allowed_qids
                    or qid in visited_qids
                    or qid in selected_qids
                ):
                    continue

                selected_qids.add(qid)
                new_entities_to_explore.append(qid)

            iter_detail["new_entities_to_explore"] = new_entities_to_explore
            if not new_entities_to_explore:
                stop_reason = "no_next_entity_to_explore"
                break

        # return retrieved_triplets
        num_iterations_used = len(iterations_detail)
        return {
            "triplets": retrieved_triplets,
            "num_iterations_used": num_iterations_used,
            "early_stopped": stop_reason == "finish" or 0 < num_iterations_used < self.max_num_iterations,
            "stop_reason": stop_reason,
            "iterations_detail": iterations_detail,
            "total_llm_calls": llm_call_count,
            "total_triplets_discovered": len(all_discovered_triplets)
        }


class GraphRetriever:

    def __init__(self, graph_traversal, graph_verbalizer, graph_reranker, pruning_reranker=None):
        self.graph_traversal = graph_traversal
        self.graph_verbalizer = graph_verbalizer
        self.graph_reranker = graph_reranker
        self.pruning_reranker = pruning_reranker

    def retrieve(self, query: str, source_nodes_label, hops=2, topk=None, max_num_relations=20, 
                max_num_triplets=100, **kwargs):
        """
        Retrieve relevant information from the graph using multi-hop traversal with pruning and reranking.

        Args:
            query: The search query
            source_nodes: List of source nodes to start from
            hops: Number of hops to traverse. Defaults to 2.
            topk: Maximum number of results to return. Defaults to None.
            max_num_relations: Maximum number of relations to keep after pruning
            max_num_triplets: Maximum number of triplets to keep after pruning
            **kwargs: Additional keyword arguments for the retrieval process

        Returns:
            list: Retrieved and reranked triplets in text form
        """
        # Initialize source nodes
        if not source_nodes_label:
            return []   

        triplets = list(set(_batch_triplets(self.graph_traversal, source_nodes_label)))

        if not triplets:
            return []
        
        # Get and filter relations
        relations = set(self.graph_verbalizer.verbalize_relations(triplets))
        if not relations:
            return []

        # Apply pruning if needed and reranker is available
        if len(relations) > max_num_relations and self.pruning_reranker:
            relations, ids = self.pruning_reranker.rerank_input_with_query(
                query, list(relations), topk=max_num_relations
            )

        # Filter triplets based on selected relations
        filtered_triplets = []
        for triplet in triplets:
            if self.graph_verbalizer.verbalize_relations([triplet])[0] in relations:
                filtered_triplets.append(triplet)

        # Merge and verbalize triplets
        merged_triplets = self.graph_verbalizer.verbalize_merge_triplets(filtered_triplets)
    
        # Apply pruning to merged triplets if needed
        if len(merged_triplets) > max_num_triplets and self.pruning_reranker:
            merged_triplets, ids = self.pruning_reranker.rerank_input_with_query(
                query, merged_triplets, topk=max_num_triplets
            )

        # Final reranking to get topk results
        retrieved_triplets, _ = self.graph_reranker.rerank_input_with_query(
            query, merged_triplets, topk=topk
        )
        return retrieved_triplets

# if __name__ == "__main__":
#     agent = AgenticRetriever()
#     prompt = agent.prompt
#     relation = prompt["relation_selection_prompt"]
#     entity = prompt["entity_selection_prompt"]
#     # print(prompt) print(relation)
#     print(entity)

if __name__ == "__main__":
    from src.aqa.graph_traversal import GraphTraversal
    from src.aqa.graph_verbalizer import GraphVerbalizer, TripletVerbalizer
    from src.aqa.graph_reranker import GraphReranker
    from src.utils.llm_clients import llm_client

    # question =  "what county is st. louis park in"
    # source_nodes_label = ["St. Louis Park Library [Q69859236]", "St. Louis Park High School [Q7401670]", "St. Louis Park Cinema 6 [Q42817040]", "St. Louis Park Theatre [Q42817055]", "St. Louis Park [Q988741]"]
    # question = "who did viggo mortensen play in lord of the rings?"
    # source_nodes_label = ["Viggo Mortensen, l’ovni, please l’ovni [Q136323673]", "Viggo Mortensen [Q171363]", "Viggo Mortensen [Q12343940]", "Viggo Mortensen [Q12340980]" ]
    question = "which company is founded later, samsung or sony?"
    source_nodes_label = ["Samsung [Q124989916]",
                          "Samsung Electronics [Q20718]",
                          "Samsung Galaxy S [Q264059]",
                          "Samsung Galaxy S6 [Q18941713]",
                          "Samsung Group [Q20716]",
                          "Sony [Q6014034]",
                          "Sony Group [Q41187]", 
                          "Sony Music Entertainment Japan [Q732503]",
                          "PlayStation 5 [Q63184502]",
                          "Sony Interactive Entertainment [Q18594]"]


    graph_traversal = GraphTraversal()
    graph_verbalizer = GraphVerbalizer()
    graph_reranker = GraphReranker()
    agent = AgenticRetriever(llm_generator=llm_client, graph_traversal=graph_traversal, graph_verbalizer=graph_verbalizer, pruning_reranker=graph_reranker)
    res = agent.retrieve(question, source_nodes_label)
    print(res)
