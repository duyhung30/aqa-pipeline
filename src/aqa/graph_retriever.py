from src.utils.tools import load_yaml, parse_response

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

    def relation_search_prune(self, query, entities, max_num_relations=20):
        """
        Search and prune relations based on relevance to the query.
        
        Args:
            query: The search query
            entities: List of entities to search from
            max_num_relations: Maximum number of relations to return
            
        Returns:
            list: Pruned list of relevant relations
        """
        triplets = list(self.graph_traversal.one_hop_triplets(entities))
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

    def retrieve(self, query: str, source_nodes, history_context=None):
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
        new_entities_to_explore = source_nodes
        if history_context is None:
            history_context = []
        retrieved_triplets = []

        for iteration in range(self.max_num_iterations):
            # Get current batch of entities to explore
            entities_to_explore = new_entities_to_explore.copy()
            new_entities_to_explore = set()

            # Get triplets for current entities
            triplets = list(self.graph_traversal.one_hop_triplets(entities_to_explore))
            if len(triplets) == 0:
                continue

            # Get and prune relevant relations
            rels = self.relation_search_prune(query, entities_to_explore, max_num_relations=20)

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
            
            if len(entities) == 0:
                continue

            # Check for early finish condition
            for ent in entities:
                if "FINISH" in ent:
                    return retrieved_triplets
            
            # Update entities for next iteration
            new_entities_to_explore = [ent.strip() for ent in entities.copy()]

        return retrieved_triplets


class GraphRetriever:

    def __init__(self, graph_traversal, graph_verbalizer, graph_reranker, pruning_reranker=None):
        self.graph_traversal = graph_traversal
        self.graph_verbalizer = graph_verbalizer
        self.graph_reranker = graph_reranker
        self.pruning_reranker = pruning_reranker

    def retrieve(self, query: str, source_nodes, hops=2, topk=None, max_num_relations=20, 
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
        if not source_nodes:
            return []   

        # Get multi-hop triplets
        # triplets = list(self.graph_traversal.multi_hop_triplets(source_nodes, hop=hops))
        # triplets = list(self.graph_traversal.one_hop_triplets(source_nodes))
        all_triplets = []
        for node in source_nodes:
            triplets = self.graph_traversal.one_hop_triplets(node)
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
#     # print(prompt)
#     print(relation)
#     print(entity)
    

