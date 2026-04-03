"""
LLM-based NER Evaluation on WikiNeural Dataset
"""

import json
import re
from typing import List, Dict, Tuple
from src.utils.llm_clients import llm_client


# ============ PART 1: Dataset Parsing ============
def parse_conllu(source_path: str) -> List[Dict]:
    """
    Parse CoNLL-U format NER file into list of sentences.
    Returns a list of dicts with keys: sid, split_type, text, tokens, labels.
    """
    sentences = []
    text = ""
    tokens = []
    labels = []

    with open(source_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line.startswith("# text = "):
                text = line.strip()[len("# text = ") :].strip()
                continue

            if line.startswith("#"):
                continue

            if "-DOCSTART-" in line:
                continue

            if line:
                fields = line.split("\t")
                token = fields[1]
                label = fields[2]

                if "-" in fields[0]:
                    start, end = fields[0].split("-")
                    num_iter = int(end) - int(start) + 1
                    label = "_".join(
                        f.readline().split("\t")[2] for _ in range(num_iter)
                    )

                if re.search(r"\w", token) is not None or re.search(
                    r"[!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~£−€¿]+", token
                ):
                    tokens.append(token)
                else:
                    tokens.append("<UNK>")

                labels.append(label)
            else:
                if len(tokens) > 0:
                    text = " ".join(tokens)
                    sentences.append(
                        {
                            "sid": f"wikineural:{len(sentences)}",
                            "split_type": "test",
                            "text": text if len(text.strip()) > 0 else text,
                            "tokens": tokens,
                            "labels": labels,
                        }
                    )
                text = ""
                tokens = []
                labels = []

    if len(tokens) > 0:
        text = " ".join(tokens)
        sentences.append(
            {
                "sid": f"wikineural:{len(sentences)}",
                "split_type": "test",
                "text": text if len(text.strip()) > 0 else text,
                "tokens": tokens,
                "labels": labels,
            }
        )

    return sentences


# ============ PART 2: LLM NER Prompting ============
def create_ner_prompt(tokens: List[str]) -> str:
    """Create prompt for LLM to perform NER on token list."""
    tokens_str = " ".join(tokens)
    prompt = f"""Given the following sentence tokens: [{tokens_str}]
Perform Named Entity Recognition (NER) and label each token with:
- B-ORG, I-ORG for Organization entities
- B-LOC, I-LOC for Location entities  
- B-MISC, I-MISC for Miscellaneous entities
- O for non-entity tokens
Output ONLY a JSON list of labels in the same order as tokens, one per line.
Example format: ["O", "O", "B-ORG", "I-ORG", "O"]
Labels:"""
    return prompt


def query_llm(prompt: str, tokens: List[str], model: str = "gpt-4") -> List[str]:
    """
    Query LLM for NER predictions using the configured LLM client.
    """
    messages = [{"role": "user", "content": prompt}]
    response = llm_client.generate(messages)

    try:
        labels = json.loads(response)
        return labels
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", response)
        if match:
            return json.loads(match.group())
        return ["O"] * len(tokens)


# ============ PART 3: Evaluation Metrics ============
def compute_ner_metrics(predictions: List[str], ground_truth: List[str]) -> Dict:
    """Compute Precision, Recall, F1 for NER."""

    def get_entities(labels: List[str]) -> List[Tuple[str, int, int]]:
        """Extract entities as (entity_type, start_idx, end_idx)"""
        entities = []
        i = 0
        while i < len(labels):
            if labels[i].startswith("B-"):
                entity_type = labels[i][2:]
                start = i
                i += 1
                while i < len(labels) and labels[i] == f"I-{entity_type}":
                    i += 1
                entities.append((entity_type, start, i - 1))
            else:
                i += 1
        return entities

    pred_entities = set(get_entities(predictions))
    true_entities = set(get_entities(ground_truth))

    tp = len(pred_entities & true_entities)
    fp = len(pred_entities - true_entities)
    fn = len(true_entities - pred_entities)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (
        2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    )

    return {"precision": precision, "recall": recall, "f1": f1}


# ============ PART 4: Main Evaluation Pipeline ============
def evaluate_llm_ner(
    dataset_path: str, model: str = "gpt-4", sample_size: int | None = None
):
    """
    Full pipeline: load data -> query LLM -> evaluate

    Args:
        dataset_path: Path to WikiNeural CoNLL-U file
        model: LLM model name
        sample_size: Limit number of sentences to evaluate
    """

    # Load and parse dataset
    sentences = parse_conllu(dataset_path)

    if sample_size:
        sentences = sentences[:sample_size]

    # Evaluate each sentence
    results = []
    for i, sentence in enumerate(sentences):
        tokens = sentence["tokens"]
        ground_truth = sentence["labels"]

        # Get LLM prediction
        prompt = create_ner_prompt(tokens)
        predictions = query_llm(prompt, tokens, model)

        # Compute metrics
        metrics = compute_ner_metrics(predictions, ground_truth)
        results.append(
            {
                "sentence_idx": i,
                "tokens": tokens,
                "ground_truth": ground_truth,
                "predictions": predictions,
                "metrics": metrics,
            }
        )

        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(sentences)} sentences...")

    # Aggregate metrics
    avg_precision = sum(r["metrics"]["precision"] for r in results) / len(results)
    avg_recall = sum(r["metrics"]["recall"] for r in results) / len(results)
    avg_f1 = sum(r["metrics"]["f1"] for r in results) / len(results)

    print(f"\n=== Results on {len(sentences)} sentences ===")
    print(f"Precision: {avg_precision:.4f}")
    print(f"Recall:    {avg_recall:.4f}")
    print(f"F1 Score:  {avg_f1:.4f}")

    return results


# ============ USAGE EXAMPLE ============
if __name__ == "__main__":
    # results = evaluate_llm_ner("wikineural_test.conllu", sample_size=10)
    sentences = parse_conllu("../data/wikineural_val.conllu")
