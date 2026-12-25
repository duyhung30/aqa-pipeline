"""
So sánh pipeline vs baseline (LLM-only) theo 3 nhóm câu hỏi:

    1. boolean      - SPARQL gold chứa ASK (trả lời Yes/No)
    2. aggregation  - field aggregation=true trong data/qald_10.json
                      (câu hỏi cần COUNT/AVG/SUM/MIN/MAX)
    3. factual      - phần còn lại (lookup / multi-hop / có điều kiện lọc)

Thứ tự ưu tiên: boolean -> aggregation -> factual (3 nhóm rời nhau).
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from evals.eval_baseline import parse_answer_list as parse_baseline_answer_list
from evals.eval_utils import (
    BASELINE_RESULTS_PATH,
    PIPELINE_RESULTS_PATH,
    PROJECT_ROOT,
    aggregate_metric_rows,
    common_arg_parser,
    compute_metrics,
    dataset_by_qid,
    hit_at_1,
    load_dataset,
    load_results,
    print_metric_table,
    result_metrics,
)

DATASET_META_PATH = PROJECT_ROOT / "data" / "qald_10.json"  # file chứa field "aggregation"


def load_dataset_meta(path: str | Path = DATASET_META_PATH) -> Dict[str, bool]:
    """Map câu hỏi (en, normalized) -> field aggregation (bool)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    mapping = {}
    for item in data["questions"]:
        en_q = ""
        for lang_item in item.get("question", []):
            if lang_item.get("language") == "en":
                en_q = lang_item.get("string", "")
                break
        mapping[en_q.strip().lower()] = item.get("aggregation") is True
    return mapping


def classify_question(question: str, sparql: str, agg_by_question: Dict[str, bool]) -> str:
    """3 nhóm: boolean -> aggregation -> factual."""
    if re.search(r"\bASK\b", sparql, re.IGNORECASE):
        return "boolean"
    if agg_by_question.get(question.strip().lower()):
        return "aggregation"
    return "factual"


def main() -> None:
    parser = common_arg_parser("Compare pipeline vs baseline by question type (boolean/aggregation/factual).")
    parser.add_argument("--baseline", default=BASELINE_RESULTS_PATH)
    args = parser.parse_args()

    dataset = dataset_by_qid(load_dataset(args.dataset))
    pipeline = load_results(args.results)
    baseline = load_results(args.baseline)
    agg_by_question = load_dataset_meta()

    pipe_by_type = defaultdict(list)
    base_by_type = defaultdict(list)
    pairwise = defaultdict(lambda: {"pipe_win": 0, "baseline_win": 0, "tie": 0})

    for qid, pipe_res in pipeline.items():
        if qid not in baseline:
            continue
        gt = dataset.get(qid, {})
        qtype = classify_question(gt.get("question", ""), gt.get("sparql", ""), agg_by_question)

        # Pipeline metrics
        pipe_metrics = result_metrics(pipe_res)
        pipe_by_type[qtype].append((*pipe_metrics, hit_at_1(pipe_res)))

        # Baseline metrics
        base_res = baseline[qid]
        base_pred = parse_baseline_answer_list(base_res.get("predicted_answer"))
        base_gold = parse_baseline_answer_list(base_res.get("answer"))
        base_metrics = compute_metrics(base_pred, base_gold)
        base_hit1 = 1.0 if base_pred and base_pred[0] in set(base_gold) else 0.0
        base_by_type[qtype].append((*base_metrics, base_hit1))

        # Pairwise theo F1
        if pipe_metrics[3] > base_metrics[3]:
            pairwise[qtype]["pipe_win"] += 1
        elif pipe_metrics[3] < base_metrics[3]:
            pairwise[qtype]["baseline_win"] += 1
        else:
            pairwise[qtype]["tie"] += 1

    order = ["boolean", "aggregation", "factual"]

    def aggregate(groups):
        return [(qtype, aggregate_metric_rows(groups[qtype])) for qtype in order if groups[qtype]]

    print_metric_table("PIPELINE BY QUESTION TYPE (boolean/aggregation/factual)", aggregate(pipe_by_type))
    print()
    print_metric_table("BASELINE BY QUESTION TYPE (boolean/aggregation/factual)", aggregate(base_by_type))

    print("\nPAIRWISE COMPARISON BY F1")
    print("=" * 72)
    print(f"{'Type':<22} {'Pipe win':>10} {'Tie':>10} {'Base win':>10} {'Delta F1':>10}")
    print("-" * 72)
    for qtype in order:
        if not pipe_by_type[qtype]:
            continue
        pipe_f1 = sum(x[3] for x in pipe_by_type[qtype]) / len(pipe_by_type[qtype])
        base_f1 = sum(x[3] for x in base_by_type[qtype]) / len(base_by_type[qtype])
        p = pairwise[qtype]
        print(
            f"{qtype:<22} {p['pipe_win']:>10} {p['tie']:>10} "
            f"{p['baseline_win']:>10} {pipe_f1 - base_f1:>10.4f}"
        )
    print("=" * 72)


if __name__ == "__main__":
    main()
