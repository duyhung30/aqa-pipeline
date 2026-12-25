import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from threading import Lock, local
from time import perf_counter


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.eval_utils import DATASET_PATH, PIPELINE_RESULTS_PATH


MAX_WORKERS = 2
_worker = local()
_init_lock = Lock()
_reranker_lock = Lock()


class LockedReranker:
    def __init__(self, reranker):
        self.reranker = reranker

    def score(self, query, texts):
        # Worker pipelines share the BGE tokenizer and model singleton.
        with _reranker_lock:
            return self.reranker.score(query, texts)


def init_worker():
    # BGE's singleton initialization is not thread-safe.
    with _init_lock:
        from src.pipeline import AQAPipeline

        pipeline = AQAPipeline(strict_errors=True)
        pipeline.linker.reranker = LockedReranker(pipeline.linker.reranker)
        _worker.pipeline = pipeline


def process_question(item):
    started = perf_counter()
    record = {
        "question": item["question"],
        "answer": list(item["answer"].values()),
        "predicted_answer": [],
    }
    try:
        result = _worker.pipeline.run(item["question"])
        if not result["answer"]:
            raise ValueError("Pipeline returned an empty or unparseable answer")
        retrieve_info = result.get("retrieve_info", {})
        record.update({
            "predicted_answer": result["answer"],
            "topic entities": result["entities"],
            "entities linking candidates": result["linked_entities"],
            "graph_context": result["graph_context"],
            "total_llm_calls": result["total_llm_calls"],
            "retrieve_info": {
                "num_iterations_used": retrieve_info.get("num_iterations_used", 0),
                "early_stopped": retrieve_info.get("early_stopped", False),
                "stop_reason": retrieve_info.get("stop_reason"),
                "total_triplets_discovered": retrieve_info.get("total_triplets_discovered", 0),
                "iterations_detail": retrieve_info.get("iterations_detail", []),
            },
            "status": "completed",
        })
    except Exception as error:
        record.update(status="error", error=f"{type(error).__name__}: {error}")
    record["elapsed_seconds"] = perf_counter() - started
    return record


def save_results(results, path):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(results, handle, indent=4, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def run_benchmark(data_file, results_file):
    data_path, results_path = Path(data_file), Path(results_file)
    if data_path.resolve() == results_path.resolve():
        raise ValueError("Dataset and results must use different files")
    with data_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("Dataset must be a list of questions")
    for i, item in enumerate(data):
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("question"), str)
            or not item["question"].strip()
            or not isinstance(item.get("answer"), dict)
        ):
            raise ValueError(f"Invalid question or answer at dataset index {i}")

    results = {}
    if results_path.exists():
        with results_path.open(encoding="utf-8") as handle:
            results = json.load(handle)
        if not isinstance(results, dict):
            raise ValueError("Results must be an object keyed by dataset index")
        # shortcut: model/prompt changes need a new results file; add a run fingerprint for automatic detection.
        valid_keys = {str(i) for i in range(len(data))}
        for key, record in results.items():
            if (
                key not in valid_keys
                or not isinstance(record, dict)
                or record.get("question") != data[int(key)]["question"]
                or record.get("answer") != list(data[int(key)]["answer"].values())
            ):
                raise ValueError(f"Cached result {key} differs from the dataset; use a new --results_file")

    indices = list(range(len(data)))
    random.Random(233).shuffle(indices)
    pending = [
        i for i in indices
        if data[i]["answer"] and not (
            results.get(str(i), {}).get("status") in (None, "completed")
            and results.get(str(i), {}).get("predicted_answer")
        )
    ]
    skipped_empty = sum(not item["answer"] for item in data)
    print(f"Questions: {len(data)} | Pending: {len(pending)} | Empty gold: {skipped_empty}")
    if not pending:
        print("Nothing to run; cached results kept. Use a new --results_file for a fresh benchmark.")
        return results

    results_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Running with {MAX_WORKERS} workers")
    started = perf_counter()
    failures = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS, initializer=init_worker) as executor:
        futures = {executor.submit(process_question, data[i]): i for i in pending}
        try:
            for completed, future in enumerate(as_completed(futures), 1):
                i = futures[future]
                record = future.result()
                results[str(i)] = record
                save_results(results, results_path)
                failures += record["status"] == "error"
                print(f"[{completed}/{len(pending)}] [{i}] {record['status']}: {record['question']}")
                if record["status"] == "error":
                    print(f"  {record['error']}")
                else:
                    print(f"  Expected: {record['answer']} | Got: {record['predicted_answer']}")
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    print(f"Completed in {perf_counter() - started:.1f}s | Errors: {failures} (retried on next run)")
    return results


def main():
    parser = argparse.ArgumentParser(description="Run the AQA benchmark with two worker threads")
    parser.add_argument("--data_file", default=DATASET_PATH)
    parser.add_argument("--results_file", default=PIPELINE_RESULTS_PATH)
    args = parser.parse_args()
    run_benchmark(args.data_file, args.results_file)


if __name__ == "__main__":
    main()
