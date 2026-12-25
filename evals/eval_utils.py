import argparse
import json
import re
import string
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATASET_PATH = PROJECT_ROOT / "data" / "qald_10-en.json"
# PIPELINE_RESULTS_PATH = OUTPUTS_DIR / "qald10_pipeline_gpt6luna_results.json"
# BASELINE_RESULTS_PATH = OUTPUTS_DIR / "qald10_baseline_gpt6luna_results.json"
PIPELINE_RESULTS_PATH = OUTPUTS_DIR / "qald10_pipeline_qwen3.8_27b_results.json"
BASELINE_RESULTS_PATH = OUTPUTS_DIR / "qald10_baseline_qwen3.8_27b_results.json"

NormalizedAnswer = Tuple[str, str]
UNICODE_PUNCTUATION = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-",
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2026": "...",
})
DATE = re.compile(
    r"(?P<year>[+-]?[0-9]{4,})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"(?:T(?P<time>[0-9]{2}:[0-9]{2}:[0-9]{2})Z)?"
)
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(path: str | Path = DATASET_PATH) -> List[Dict[str, Any]]:
    return load_json(path)


def load_results(path: str | Path = PIPELINE_RESULTS_PATH) -> Dict[str, Dict[str, Any]]:
    return load_json(path)


def dataset_by_qid(dataset: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(i): item for i, item in enumerate(dataset)}


def normalize_unicode_punctuation(answer: str) -> str:
    return unicodedata.normalize("NFC", answer).translate(UNICODE_PUNCTUATION).strip()


def normalize_text(s: Any) -> str:
    """Normalize free text; do not use this to compare numeric/date answers."""
    s = normalize_unicode_punctuation(str(s))

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", "", text)

    def white_space_fix(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.casefold())))


def convert_date(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    date = DATE.fullmatch(normalize_unicode_punctuation(value))
    if not date:
        return value
    # shortcut: recognize date syntax only; add calendar validation for untrusted date input.
    year = int(date["year"])
    signed_year = ("-" if year < 0 else "") + f"{abs(year):04d}"
    result = f"{signed_year}-{date['month']}-{date['day']}"
    clock = date["time"]
    if clock and clock != "00:00:00":
        return f"{result}T{clock}Z"
    return result


def normalize_answer(answer: str) -> NormalizedAnswer:
    """Normalize ONE parsed answer as (kind, value), preserving numeric/date signs."""
    if not isinstance(answer, str):
        raise TypeError("Expected one parsed answer string.")
    text = normalize_unicode_punctuation(answer)
    if not text:
        raise ValueError("Empty answers must be handled by the parser.")

    date = DATE.fullmatch(text)
    if date:
        kind = "datetime" if date["time"] and date["time"] != "00:00:00" else "date"
        return kind, convert_date(text)
    if NUMBER.fullmatch(text):
        number = Decimal(text)
        if number == 0:
            return "number", "0"
        value = format(number, "f")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        return "number", value
    return "text", normalize_text(text)


def parse_answer_list(answer_text: Any) -> List[NormalizedAnswer]:
    """Pipeline: preserve list elements; split commas only for a scalar string."""
    if isinstance(answer_text, list):
        answers = answer_text
    elif isinstance(answer_text, str) and "," in answer_text:
        answers = [a.strip() for a in answer_text.split(",")]
    else:
        answers = [answer_text]

    normalized = []
    for answer in answers:
        if answer is None:
            continue
        if not isinstance(answer, (str, int, float, bool)):
            raise TypeError("Each answer must be a string or scalar number/boolean.")
        text = str(answer)
        if not text.strip():
            continue
        normalized.append(normalize_answer(text))
    return normalized


def compute_metrics(
    pred_list: Sequence[NormalizedAnswer], gold_list: Sequence[NormalizedAnswer]
) -> Tuple[float, float, float, float]:
    """Per-question EM uses multiplicities; P/R/F1 use unique answers."""
    pred_set = set(pred_list)
    gold_set = set(gold_list)

    if len(gold_set) == 0 and len(pred_set) == 0:
        return 1.0, 1.0, 1.0, 1.0

    if len(gold_set) == 0 or len(pred_set) == 0:
        return 0.0, 0.0, 0.0, 0.0

    em = 1.0 if Counter(pred_list) == Counter(gold_list) else 0.0
    tp = len(gold_set & pred_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return em, precision, recall, f1


def result_metrics(res: Dict[str, Any]) -> Tuple[float, float, float, float]:
    return compute_metrics(
        parse_answer_list(res.get("predicted_answer")),
        parse_answer_list(res.get("answer")),
    )


def hit_at_1(res: Dict[str, Any]) -> float:
    true_answers = parse_answer_list(res.get("answer"))
    pred_answers = parse_answer_list(res.get("predicted_answer"))
    if pred_answers and pred_answers[0] in set(true_answers):
        return 1.0
    return 0.0


def aggregate_metric_rows(rows: Iterable[Tuple[float, float, float, float, float]]) -> Dict[str, float]:
    rows = list(rows)
    n = len(rows)
    if n == 0:
        return {"count": 0, "em": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "hit@1": 0.0}
    return {
        "count": n,
        "em": sum(r[0] for r in rows) / n,
        "precision": sum(r[1] for r in rows) / n,
        "recall": sum(r[2] for r in rows) / n,
        "f1": sum(r[3] for r in rows) / n,
        "hit@1": sum(r[4] for r in rows) / n,
    }


def print_metric_table(title: str, rows: Sequence[Tuple[str, Dict[str, float]]]) -> None:
    print("=" * 88)
    print(title)
    print("=" * 88)
    print(f"{'Category':<28} {'Count':>6} {'EM':>8} {'P':>8} {'R':>8} {'F1':>8} {'Hit@1':>8}")
    print("-" * 88)
    for category, stats in rows:
        if stats["count"] == 0:
            continue
        print(
            f"{category:<28} {int(stats['count']):>6} "
            f"{stats['em']:>8.4f} {stats['precision']:>8.4f} "
            f"{stats['recall']:>8.4f} {stats['f1']:>8.4f} {stats['hit@1']:>8.4f}"
        )
    print("=" * 88)


def evaluate_results(
    results_path: str | Path,
    parser: Callable[[Any], List[NormalizedAnswer]] = parse_answer_list,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate prediction records using the supplied answer list parser."""
    results = load_json(results_path)
    total = len(results)
    em_total = 0.0
    precision_total = 0.0
    recall_total = 0.0
    f1_total = 0.0
    hit1_total = 0.0
    details = []

    for qid, data in results.items():
        true_answers = parser(data.get("answer"))
        pred_answers = parser(data.get("predicted_answer"))
        hit1 = 1.0 if pred_answers and pred_answers[0] in set(true_answers) else 0.0
        em, precision, recall, f1 = compute_metrics(pred_answers, true_answers)

        em_total += em
        precision_total += precision
        recall_total += recall
        f1_total += f1
        hit1_total += hit1

        details.append(
            {
                "qid": qid,
                "question": data.get("question"),
                "true_answers": data.get("answer"),
                "pred_answers": data.get("predicted_answer"),
                "normalized_true": true_answers,
                "normalized_pred": pred_answers,
                "em": em,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "hit@1": hit1,
            }
        )

    metrics = {
        "exact_match": em_total / total,
        "precision": precision_total / total,
        "recall": recall_total / total,
        "f1": f1_total / total,
        "hit@1": hit1_total / total,
        "total_questions": total,
    }
    return metrics, details


def print_evaluation_summary(metrics: Dict[str, Any]) -> None:
    """Print aggregate EM, Precision, Recall, F1, and Hit@1 metrics."""
    print("=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"Total Questions:     {metrics['total_questions']}")
    print(
        f"Exact Match (EM):    {metrics['exact_match']:.4f} ({metrics['exact_match'] * 100:.2f}%)"
    )
    print(
        f"Precision:           {metrics['precision']:.4f} ({metrics['precision'] * 100:.2f}%)"
    )
    print(
        f"Recall:              {metrics['recall']:.4f} ({metrics['recall'] * 100:.2f}%)"
    )
    print(f"F1 Score:            {metrics['f1']:.4f} ({metrics['f1'] * 100:.2f}%)")
    print(
        f"Hit@1:               {metrics['hit@1']:.4f} ({metrics['hit@1'] * 100:.2f}%)"
    )
    print("=" * 60)


def common_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", default=DATASET_PATH)
    parser.add_argument("--results", default=PIPELINE_RESULTS_PATH)
    return parser
