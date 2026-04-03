from typing import List, Dict, Any
from src.aqa.ner import GLiNERComponent
from src.aqa.el import WikidataLinker
from src.aqa.graph_traversal import GraphTraversal
from src.aqa.graph_verbalizer import GraphVerbalizer, TripletVerbalizer
from src.aqa.graph_reranker import GraphReranker
from src.aqa.graph_retriever import GraphRetriever
# from src.utils.llm_clients import LLMClient

import logging

logger = logging.getLogger(__name__)


class AQAPipeline:
    def __init__(
        self,

        # Graph config
        graph_hops: int = 1,
        graph_topk: int = 10,
    ):
        # 1. Initialize NER
        logger.info("Initializing NER comoponent")
        self.ner = GLiNERComponent()

        # 2. Initialize Entity Linking
        logger.info("Initializing Entity Linking component")
        self.linker = WikidataLinker()

        # 3. Initialize Graph components
        logger.info("Initializing Graph components...")
        self.graph_traversal = GraphTraversal()
        self.graph_verbalizer = GraphVerbalizer(
            graph_verbalizer=TripletVerbalizer()
        )
        self.graph_reranker = GraphReranker()
        self.graph_retriever = GraphRetriever(
            graph_traversal=self.graph_traversal,
            graph_verbalizer=self.graph_verbalizer,
            graph_reranker=self.graph_reranker,
            pruning_reranker=None
        )

        self.graph_hops = graph_hops
        self.graph_topk = graph_topk

        # 4. Initialize LLM
        # logger.info("Initializing LLM...")
        # self.llm = LLMClient(provider="ollama")

    def _extract_entities(self, question: str) -> List[Dict[str, Any]]:
        """Step 1: Extract entities using NER."""
        logger.info(f"Step 1: Extracting entities from question: {question}")
        entities = self.ner(question)
        logger.info(f"  Found {len(entities)} entities")
        return entities
    
    def _link_entities(
        self,
        entities: List[Dict[str, Any]],
        question: str
    ) -> List[Dict[str, Any]]:
        """Step 2: Link entities to Wikidata.
        return format:
        [
          {
            "text": "Steve Jobs",
            "label": "person",
            "start": 30,
            "end": 40,
            "score": 0.99,
            "candidates": [
              {
                "id": "Q19837",
                "label": "Steve Jobs",
                "description": "American entrepreneur; co-founder of Apple Inc. (1955–2011)",
                "rerank_score": -0.86
              },
              {
                "id": "Q625645",
                "label": "Steve Jobs",
                "description": "2011 authorized biography by Walter Isaacson",
                "rerank_score": -9.10
              }
              // ... các ứng viên khác
            ]
          }
        ]
        """
        logger.info("Step 2: Linking entities to Wikidata...")
        linked_entities = []
        
        for entity in entities:
            # Lấy danh sách ứng viên (đã được sắp xếp điểm bởi reranker)
            candidates = self.linker.link(entity, question=question)
            
            # Tạo dictionary mới: giữ nguyên thông tin entity cũ và đính kèm list candidates
            linked = {
                **entity,
                "candidates": candidates  # Gắn toàn bộ mảng candidates vào đây
            }
            linked_entities.append(linked)
            
            # Ghi log số lượng ứng viên tìm được thay vì in ra best candidate
            num_candidates = len(candidates) if candidates else 0
            logger.info(f"  Entity '{entity['text']}': Tìm thấy {num_candidates} ứng viên.")
        
        return linked_entities    

    def _retrieve_graph_context(
        self,
        linked_entities: List[Dict[str, Any]],
        question: str
    ) -> List[str]:
        """Step 3: Retrieve knowledge graph context."""
        logger.info("Step 3: Retrieving graph context...")
        
        # Get Wikidata IDs as source nodes
        source_nodes = []

        for ent in linked_entities:
            candidates = ent.get("candidates", [])

            for cand in candidates:
                if cand.get("id"):
                    source_nodes.append(cand["id"])

        source_nodes = list(set(source_nodes))
        
        if not source_nodes:
            logger.warning("  No source nodes for graph retrieval")
            return []
        
        # Retrieve triplets from graph
        triplets = self.graph_retriever.retrieve(
            query=question,
            source_nodes=source_nodes,
            hops=self.graph_hops,
            topk=self.graph_topk
        )
        
        logger.info(f"  Retrieved {len(triplets)} triplets")
        return triplets
    
    def _generate_answer(
        self,
        question: str,
        entities: List[Dict[str, Any]],
        graph_context: List[str]
    ) -> str:
        """Step 4: Generate answer using LLM with Chain of Thought."""
        logger.info("Step 4: Generating answer with LLM...")
        
        # Build context
        entity_info = "\n".join([
            f"- {e['text']} ({e.get('label', 'UNK')}) -> {e.get('wikidata_label', 'N/A')} (ID: {e.get('wikidata_id', 'N/A')})"
            for e in entities
        ])
        
        kg_context = "\n".join([
            f"- {triplet}" for triplet in graph_context
        ])
        
        # Chain of Thought prompt
        prompt = f"""You are a helpful AI assistant. Use Chain of Thought to answer the question.
Question: {question}
Extracted Entities:
{entity_info}
Knowledge Graph Context:
{kg_context if kg_context else "No graph context available."}
Instructions:
1. Think step by step about how to answer the question
2. Use the entity information and knowledge graph context to support your reasoning
3. Provide your final answer clearly
Let's think step by step:
"""
        
        # Generate (replace with actual LLM call)
        try:
            answer = self.llm.generate(prompt)
        except NotImplementedError:
            answer = "LLM not implemented. Please configure your LLM API."
        
        return answer
    
    def run(self, question: str) -> Dict[str, Any]:
        """
        Run the complete pipeline.
        
        Args:
            question: Input question
            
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
        entities = self._extract_entities(question)
        
        # Step 2: Entity Linking
        linked_entities = self._link_entities(entities, question)
        
        # Step 3: Graph Retrieval
        graph_context = self._retrieve_graph_context(linked_entities, question)
        
        # # Step 4: Generate Answer
        # answer = self._generate_answer(question, linked_entities, graph_context)
        
        return {
            "question": question,
            "entities": entities,
            "linked_entities": linked_entities,
            "graph_context": graph_context,
            # "answer": answer
        }
    
    def run_step_by_step(self, question: str) -> Dict[str, Any]:
        """
        Run pipeline step by step and return intermediate results.
        Useful for debugging.
        """
        logger.info("=" * 50)
        logger.info("Running pipeline step by step")
        logger.info("=" * 50)
        
        # Step 1
        entities = self._extract_entities(question)
        print("\n=== STEP 1: NER ===")
        for e in entities:
            print(f"  {e['text']} -> {e.get('label', 'UNK')}")
        
        # Step 2
        linked_entities = self._link_entities(entities, question)
        print("\n=== STEP 2: Entity Linking ===")
        for e in linked_entities:
            print(f"  {e['text']} -> {e.get('wikidata_label')} ({e.get('wikidata_id')})")
        
        # Step 3
        graph_context = self._retrieve_graph_context(linked_entities, question)
        print("\n=== STEP 3: Graph Context ===")
        for t in graph_context[:5]:  # Show first 5
            print(f"  {t}")
        
        # Step 4
        # answer = self._generate_answer(question, linked_entities, graph_context)
        # print("\n=== STEP 4: Generated Answer ===")
        # print(answer)
        
        return {
            "question": question,
            "entities": entities,
            "linked_entities": linked_entities,
            "graph_context": graph_context,
            # "answer": answer
        }

if __name__ == "__main__":
    question =  "what county is st. louis park in"
    pipeline = AQAPipeline()
    res = pipeline.run(question)
    # print(res)
    graph_contexts = res["graph_context"]
    for ctx in graph_contexts:
        print(f"{ctx}")



        

