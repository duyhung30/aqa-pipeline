from src.utils.tools import load_yaml, parse_response, extract_qid, parse_label_qid, parse_qid_label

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
        # triplets = list(self.graph_traversal.one_hop_triplets(entities))
        all_triplets = []
        for entity in entities_label:
            id, label = parse_qid_label(entity)
            triplet = self.graph_traversal.one_hop_triplets(id, label)
            all_triplets.extend(triplet)
        triplets = list(set(all_triplets))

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
            list: Retrieved triplets in text form, maintaining the order of discovery
        """
        new_entities_to_explore = source_nodes_label
        if history_context is None:
            history_context = []
        retrieved_triplets = []

        all_discovered_triplets = []

        for iteration in range(self.max_num_iterations):
            # Get current batch of entities to explore
            entities_to_explore = new_entities_to_explore.copy()
            new_entities_to_explore = set()

            # Get triplets for current entities
            # triplets = list(self.graph_traversal.one_hop_triplets(entities_to_explore))
            all_triplets = []
            for entity in entities_to_explore:
                id, label = parse_qid_label(entity)
                triplet = self.graph_traversal.one_hop_triplets(id, label)
                all_triplets.extend(triplet)

            triplets = list(set(all_triplets))
            all_discovered_triplets.extend(triplets)

            if len(triplets) == 0:
                continue

            # Get and prune relevant relations
            rels = self.relation_search_prune(query, entities_to_explore, max_num_relations=20)

            # Delete this after done
            # print("Relations:")
            # for rel in rels:
            #     print(rel)
            # print("_"*20)

            # Delete this after done
            # print("Entities to explore:")
            # for ent in entities_to_explore:
            #     print(ent)
            # print("_"*20)

            # Select top relations using LLM
            prompt = self.prompt["relation_selection_prompt"]
            prompt = prompt.format(
                question=query,
                entity="\n".join(entities_to_explore),
                relations=rels
            )
            response = self.llm_generator.generate(prompt)

            # Parse selected relations
            top_rels = parse_response(response, r"<selected>(.*?)</selected>")
            if len(top_rels) == 0:
                top_rels = [rel.strip() for rel in response.split("\n")]
            else:
                top_rels = [rel.strip() for rel in top_rels]

            # Delete this after done
            # print("Top Relations:")
            # for rel in top_rels:
            #     print(rel)
            # print("_"*20)


            # Filter triplets based on selected relations
            current_entity_relations_list = []
            for triplet in triplets:
                if self.graph_verbalizer.verbalize_relations([triplet])[0] in top_rels:
                    current_entity_relations_list.append(triplet)

            if len(current_entity_relations_list) == 0:
                continue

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

            # Select next entities to explore
            prompt = self.prompt["entity_selection_prompt"]
            prompt = prompt.format(
                question=query,
                graph_context="\n".join(history_context)
            )
            response = self.llm_generator.generate(prompt)
            entities = parse_response(response, r"<next-entities>(.*?)</next-entities>")

            # Delete this after done 
            # print("Selected Entities:")
            # for ent in entities:
            #     print(ent)
            # print("_"*20)
            
            if len(entities) == 0:
                continue

            # Check for early finish condition
            for ent in entities:
                if "FINISH" in ent:
                    return retrieved_triplets
            
            # Update entities for next iteration
            new_entities_to_explore = [ent.strip() for ent in entities.copy()]

            # Delete this after done
            # print("Next Entities to explore:")
            # for ent in new_entities_to_explore:
            #     print(ent)
            # print("_"*20)

            # next_entity_ids = set()
            # for ent in entities:
            #     ent = ent.strip()
            #     qid = extract_qid(ent)
            #
            #     if qid:
            #         next_entity_ids.add(qid)
            #     else:
            #         # LLM chỉ trả về label → scan triplets để tìm QID
            #         for triplet in all_discovered_triplets:
            #             if ent in triplet[2]:
            #                 qid = extract_qid(triplet[2])
            #                 next_entity_ids.add(qid)
            #               
            # if len(next_entity_ids) == 0:
            #     continue
            #
            # # entity_qids_to_explore = next_entity_ids
            # # new_entities_to_explore = next_entity_ids
            # new_entities_to_explore.update(next_entity_ids)


        return retrieved_triplets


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

        # Get multi-hop triplets
        # triplets = list(self.graph_traversal.multi_hop_triplets(source_nodes, hop=hops))
        # triplets = list(self.graph_traversal.one_hop_triplets(source_nodes))
        all_triplets = []
        for node in source_nodes_label:
            id, label = parse_qid_label(node)
            triplets = self.graph_traversal.one_hop_triplets(id, label)
            all_triplets.extend(triplets)

        triplets = list(set(all_triplets))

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

# if __name__ == "__main__":
#     from src.aqa.graph_traversal import GraphTraversal
#     from src.aqa.graph_verbalizer import GraphVerbalizer, TripletVerbalizer
#     from src.aqa.graph_reranker import GraphReranker
#     from src.utils.llm_clients import LLMClient
#
#     # question =  "what county is st. louis park in"
#     # source_nodes_label = ["St. Louis Park Library [Q69859236]", "St. Louis Park High School [Q7401670]", "St. Louis Park Cinema 6 [Q42817040]", "St. Louis Park Theatre [Q42817055]", "St. Louis Park [Q988741]"]
#     question = "who did viggo mortensen play in lord of the rings?"
#     source_nodes_label = ["Viggo Mortensen, l’ovni, please l’ovni [Q136323673]", "Viggo Mortensen [Q171363]", "Viggo Mortensen [Q12343940]", "Viggo Mortensen [Q12340980]" ]
#
#     llm_client = LLMClient(provider="openai")
#     graph_traversal = GraphTraversal()
#     graph_verbalizer = GraphVerbalizer()
#     graph_reranker = GraphReranker()
#     agent = AgenticRetriever(llm_generator=llm_client, graph_traversal=graph_traversal, graph_verbalizer=graph_verbalizer, pruning_reranker=graph_reranker)
#     res = agent.retrieve(question, source_nodes_label)
#     print(res)
