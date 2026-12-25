import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from evals.eval_utils import (
    PIPELINE_RESULTS_PATH,
    evaluate_results,
    print_evaluation_summary,
)

INPUT_FILE = PIPELINE_RESULTS_PATH


def evaluate(results_path: str | Path):
    return evaluate_results(results_path)


def main():
    metrics, _ = evaluate(INPUT_FILE)
    print_evaluation_summary(metrics)


if __name__ == "__main__":
    main()
