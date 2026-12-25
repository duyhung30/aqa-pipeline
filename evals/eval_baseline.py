import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from evals.eval_utils import (
    BASELINE_RESULTS_PATH,
    evaluate_results,
    parse_answer_list as parse_pipeline_answer_list,
    print_evaluation_summary,
)

INPUT_FILE = BASELINE_RESULTS_PATH

def parse_answer_list(answer_text):
    """Baseline: split commas even inside list elements, then normalize each answer."""
    answers = answer_text if isinstance(answer_text, list) else [answer_text]
    parts = []
    for answer in answers:
        if isinstance(answer, str):
            parts.extend(answer.split(","))
        else:
            parts.append(answer)
    return parse_pipeline_answer_list(parts)


def evaluate(results_path: str | Path):
    return evaluate_results(results_path, parser=parse_answer_list)


def main():
    metrics, _ = evaluate(INPUT_FILE)
    print_evaluation_summary(metrics)


if __name__ == "__main__":
    main()
