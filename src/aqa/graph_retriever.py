import re

from src.utils.tools import load_yaml, parse_response, parse_qid_label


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
        qids, source_labels=source_labels,
    )


class AgenticRetriever:
    def __init__(self, llm_generator, graph_traversal, graph_verbalizer, max_num_iterations=3):
        """
        Initialize the AgenticRetriever.

        Args:
            llm_generator: Language model for generating responses
            graph_traversal: Component for traversing the graph
            graph_verbalizer: Component for converting graph elements to text
            max_num_iterations (int): Maximum number of exploration iterations
        """
        self.llm_generator = llm_generator
        self.graph_traversal = graph_traversal
        self.graph_verbalizer = graph_verbalizer
        self.max_num_iterations = max_num_iterations
        self.prompt = load_yaml("../prompts/agent_prompts.yaml")

    def retrieve(self, query: str, source_nodes_label, history_context=None):
        """
        Retrieve relevant information from the graph using an iterative exploration strategy.

        Args:
            query: The search query
            source_nodes_label: List of source nodes to start exploration from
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
                "relations_selected": [],
                "triplets_found_count": 0,
                "entities_selected": [],
                "new_entities_to_explore": [],
                "triplets_added": [],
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

            rels = list(set(self.graph_verbalizer.verbalize_relations(triplets)))

            # Select top relations using LLM
            prompt = self.prompt["relation_selection_prompt"].format(
                question=query,
                entity="\n".join(entities_to_explore),
                relations=rels,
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
            current_entity_relations_list = [
                triplet
                for triplet in triplets
                if self.graph_verbalizer.verbalize_relations([triplet])[0] in top_rels
            ]

            if len(current_entity_relations_list) == 0:
                stop_reason = "no_selected_relations"
                break

            # Verbalize and merge triplets
            text_triplets = self.graph_verbalizer.verbalize_merge_triplets(current_entity_relations_list)

            # Add new context to history and track retrieved triplets
            for text_triplet in text_triplets:
                if text_triplet not in history_context:
                    history_context.append(text_triplet)
                    retrieved_triplets.append(text_triplet)
                    iter_detail["triplets_added"].append(text_triplet)

            # Select next entities to explore
            prompt = self.prompt["entity_selection_prompt"].format(
                question=query,
                graph_context="\n".join(history_context),
                visited_entities="\n".join(visited_entities_list),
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

        num_iterations_used = len(iterations_detail)
        return {
            "triplets": retrieved_triplets,
            "num_iterations_used": num_iterations_used,
            "early_stopped": stop_reason == "finish" or 0 < num_iterations_used < self.max_num_iterations,
            "stop_reason": stop_reason,
            "iterations_detail": iterations_detail,
            "total_llm_calls": llm_call_count,
            "total_triplets_discovered": len(all_discovered_triplets),
        }


if __name__ == "__main__":
    from src.aqa.graph_traversal import GraphTraversal
    from src.aqa.graph_verbalizer import TripletVerbalizer
    from src.utils.llm_clients import llm_client

    question = "which company is founded later, samsung or sony?"
    source_nodes_label = [
        "Samsung [Q124989916]",
        "Samsung Electronics [Q20718]",
        "Samsung Galaxy S [Q264059]",
        "Samsung Galaxy S6 [Q18941713]",
        "Samsung Group [Q20716]",
        "Sony [Q6014034]",
        "Sony Group [Q41187]",
        "Sony Music Entertainment Japan [Q732503]",
        "PlayStation 5 [Q63184502]",
        "Sony Interactive Entertainment [Q18594]",
    ]

    graph_traversal = GraphTraversal()
    graph_verbalizer = TripletVerbalizer()
    agent = AgenticRetriever(
        llm_generator=llm_client,
        graph_traversal=graph_traversal,
        graph_verbalizer=graph_verbalizer,
    )
    res = agent.retrieve(question, source_nodes_label)
    print(res)
