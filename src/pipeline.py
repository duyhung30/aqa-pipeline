import json
import logging
from time import perf_counter
from typing import Any, Callable, Dict, List, Tuple

from src.aqa.el import WikidataLinker
from src.aqa.graph_retriever import AgenticRetriever
from src.aqa.graph_traversal import GraphTraversal
from src.aqa.graph_verbalizer import TripletVerbalizer
from src.aqa.llm_ner import LLMNER
from src.utils.llm_clients import LLMClient, llm_client
from src.utils.tools import load_yaml, parse_response

logger = logging.getLogger(__name__)


class AQAPipeline:
    def __init__(self, strict_errors: bool = False):
        self.llm = (
            LLMClient(llm_client.provider, strict_errors=True)
            if strict_errors else llm_client
        )

        logger.info("Initializing NER component")
        self.ner = LLMNER(self.llm)

        logger.info("Initializing Entity Linking component")
        self.linker = WikidataLinker(strict_errors=strict_errors)

        logger.info("Initializing Graph components...")
        self.graph_traversal = GraphTraversal(strict_errors=strict_errors)
        self.graph_verbalizer = TripletVerbalizer()
        self.agentic_retriever = AgenticRetriever(
            llm_generator=self.llm,
            graph_traversal=self.graph_traversal,
            graph_verbalizer=self.graph_verbalizer,
        )
        self.answer_prompt = load_yaml("../prompts/generation_prompts2.yaml")["generate-response-qa"]

    def _extract_entities(self, question: str):
        """Step 1: Extract entities using NER."""
        logger.info(f"Step 1: Extracting entities from question: {question}")
        entities = self.ner(question)
        logger.info(f"  Found {len(entities)} entities")
        return entities

    def _link_entities(
        self,
        entities: List,
        question: str,
    ) -> List[Dict[str, Any]]:
        """Step 2: Link entities to Wikidata."""
        logger.info("Step 2: Linking entities to Wikidata...")
        linked_entities = []

        for entity in entities:
            entity_text = entity["text"] if isinstance(entity, dict) else entity
            candidates = self.linker.link(entity_text, question=question)
            linked_entities.append({
                "text": entity_text,
                "candidates": candidates,
            })

            num_candidates = len(candidates) if candidates else 0
            logger.info(f"  Entity '{entity_text}': Tìm thấy {num_candidates} ứng viên.")

        return linked_entities

    def _retrieve_graph_context(
        self,
        linked_entities: List[Dict[str, Any]],
        question: str,
    ):
        """Step 3: Retrieve outgoing claims through the Wikidata Action API."""
        logger.info("Step 3: Retrieving graph context via wbgetentities...")

        source_nodes = []
        for ent in linked_entities:
            for cand in ent.get("candidates", []):
                label = cand.get("label", "")
                qid = cand.get("id", "")
                source_nodes.append(f"{label} [{qid}]")

        source_nodes = list(set(source_nodes))

        if not source_nodes:
            logger.warning("  No source nodes for graph retrieval")
            return {
                "triplets": [],
                "num_iterations_used": 0,
                "early_stopped": False,
                "stop_reason": "no_source_nodes",
                "iterations_detail": [],
                "total_llm_calls": 0,
                "total_triplets_discovered": 0,
            }

        retrieve_result = self.agentic_retriever.retrieve(
            query=question,
            source_nodes_label=source_nodes,
        )
        logger.info(f"  Retrieved {len(retrieve_result['triplets'])} triplets")
        logger.info(f"  Iterations used: {retrieve_result['num_iterations_used']}")
        logger.info(f"  Early stopped: {retrieve_result['early_stopped']}")
        logger.info(f"  Iterations detail: {retrieve_result['iterations_detail']}")
        logger.info(f"  Total LLM calls: {retrieve_result['total_llm_calls']}")
        logger.info(f"  Total triplets discovered: {retrieve_result['total_triplets_discovered']}")

        return retrieve_result

    def _generate_answer(
        self,
        question: str,
        graph_context: List[str] | None = None,
    ) -> Tuple[List[str], str]:
        if graph_context is None:
            graph_context = []
        user_prompt_formatted = self.answer_prompt.format(
            question=question,
            graph_context=graph_context,
        )
        response = self.llm.generate(prompt=user_prompt_formatted)
        answers = parse_response(response, r"<answers>(.*?)</answers>")
        return answers, response

    def run(
        self,
        question: str,
        on_progress: Callable[[str], None] | None = None,
        on_step_result: Callable[[Dict[str, Any]], None] | None = None,
    ) -> Dict[str, Any]:
        """
        Run the complete pipeline.

        Args:
            question: Input question
            on_progress: Called before each step starts.
            on_step_result: Receives completed intermediate results before the next
                step starts. The final answer is returned by this method.

        Returns:
            Dict containing:
                - question: original question
                - entities: extracted entities
                - linked_entities: entities with Wikidata links
                - graph_context: retrieved KG triplets
                - answer: generated answer
        """
        logger.info(f"Running pipeline for question: {question}")

        # Step 1: NER
        if on_progress is not None:
            on_progress("Entity recognition")
        entities = self._extract_entities(question)
        if on_step_result is not None:
            on_step_result({"entities": entities})

        # Step 2: Entity Linking
        if on_progress is not None:
            on_progress("Wikidata entity linking")
        linked_entities = self._link_entities(entities, question)
        if on_step_result is not None:
            on_step_result({"linked_entities": linked_entities})

        # Step 3: Graph Retrieval
        if on_progress is not None:
            on_progress("Wikidata graph retrieval")
        retrieve_result = self._retrieve_graph_context(linked_entities, question)
        total_llm_calls = retrieve_result.get("total_llm_calls", 0) + 2

        graph_context = retrieve_result.get("triplets", [])
        retrieve_info = {
            "num_iterations_used": retrieve_result.get("num_iterations_used", 0),
            "early_stopped": retrieve_result.get("early_stopped", False),
            "stop_reason": retrieve_result.get("stop_reason"),
            "total_triplets_discovered": retrieve_result.get("total_triplets_discovered", 0),
            "iterations_detail": retrieve_result.get("iterations_detail", []),
        }
        if on_step_result is not None:
            on_step_result({"graph_context": graph_context, "retrieve_info": retrieve_info})

        # Step 4: Generate Answer
        if on_progress is not None:
            on_progress("Answer generation")
        answer, response = self._generate_answer(question, graph_context)

        return {
            "question": question,
            "entities": entities,
            "linked_entities": linked_entities,
            "total_llm_calls": total_llm_calls,
            "graph_context": graph_context,
            "retrieve_info": retrieve_info,
            "answer": answer,
            "response": response,
        }


if __name__ == "__main__":
    question = "Who are the founder of Microsoft"
    pipeline = AQAPipeline(strict_errors=False)

    started = perf_counter()
    record = {
        "question": question,
        "predicted_answer": [],
    }

    try:
        res = pipeline.run(question)
        if not res["answer"]:
            raise ValueError("Pipeline returned an empty or unparseable answer")

        record.update({
            "predicted_answer": res["answer"],
            "topic entities": res["entities"],
            "entities linking candidates": res["linked_entities"],
            "graph_context": res["graph_context"],
            "total_llm_calls": res["total_llm_calls"],
            "retrieve_info": res["retrieve_info"],
            "status": "completed",
        })
    except Exception as error:
        record.update(
            status="error",
            error=f"{type(error).__name__}: {error}",
        )

    record["elapsed_seconds"] = perf_counter() - started
    print(json.dumps(record, indent=4, ensure_ascii=False))
