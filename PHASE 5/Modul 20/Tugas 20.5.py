
import json

from pathlib import Path
from dataclasses import dataclass
from typing import Callable

# ==========================================
# PHASE 5 - MODUL 20.5
# AUTOMATED REGRESSION TESTING
# ==========================================

BASE_DIR = Path(__file__).parent

BASELINE_PATH = (
    BASE_DIR / "baselines" / "eval_baseline.json"
)


# ==========================================
# REGRESSION TEST CASE
# ==========================================

@dataclass
class RegressionTestCase:

    id: str

    input: dict

    expected: dict

    eval_fns: list[str]


# ==========================================
# LOCAL EVALUATION
# ==========================================

def tokenize(text):

    import re

    return set(
        re.findall(
            r"\b[a-zA-Z0-9]+\b",
            text.lower()
        )
    )


def calculate_overlap(answer, context):

    answer_words = tokenize(answer)

    context_words = tokenize(context)

    if not answer_words:
        return 0.0

    return (
        len(answer_words.intersection(context_words))
        / len(answer_words)
    )


def run_eval_suite(cases):

    results = []

    for case in cases:

        faithfulness = calculate_overlap(
            case["answer"],
            case["context"]
        )

        relevance = calculate_overlap(
            case["question"],
            case["answer"]
        )

        hallucination = calculate_overlap(
            case["answer"],
            case["context"]
        )

        results.append({
            "question": case["question"],
            "faithfulness": round(faithfulness, 4),
            "answer_relevance": round(relevance, 4),
            "hallucination": round(hallucination, 4)
        })

    metrics = [
        "faithfulness",
        "answer_relevance",
        "hallucination"
    ]

    if not results:

        return {
            "summary": {"n": 0},
            "results": []
        }

    summary = {
        metric: round(
            sum(item[metric] for item in results)
            / len(results),
            4
        )
        for metric in metrics
    }

    summary["n"] = len(results)

    return {
        "summary": summary,
        "results": results
    }


# ==========================================
# REGRESSION SUITE
# ==========================================

class RegressionSuite:

    def __init__(
        self,
        baseline_path=BASELINE_PATH
    ):

        self.baseline_path = Path(
            baseline_path
        )

        self._baseline = self._load_baseline()

    def _load_baseline(self):

        if self.baseline_path.exists():

            return json.loads(
                self.baseline_path.read_text(
                    encoding="utf-8"
                )
            )

        return {}

    def save_baseline(self, results):

        self.baseline_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.baseline_path.write_text(
            json.dumps(
                results,
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        self._baseline = results

        print(
            f"Baseline saved to {self.baseline_path}"
        )

    def compare_to_baseline(
        self,
        current,
        threshold=0.05
    ):

        regressions = []

        for metric, current_score in current.get(
            "summary", {}
        ).items():

            if metric == "n":
                continue

            baseline_score = self._baseline.get(
                "summary", {}
            ).get(metric)

            if baseline_score is None:
                continue

            drop = baseline_score - current_score

            if drop > threshold:

                regressions.append({
                    "metric": metric,
                    "baseline": baseline_score,
                    "current": current_score,
                    "drop": round(drop, 4)
                })

        return regressions


# ==========================================
# LOCAL PIPELINE
# ==========================================

def local_pipeline(question):

    documents = [
        "Python is a programming language.",
        "FastAPI is a Python web framework.",
        "RAG means Retrieval-Augmented Generation."
    ]

    question_words = tokenize(question)

    ranked = []

    for document in documents:

        score = len(
            question_words.intersection(
                tokenize(document)
            )
        )

        if score > 0:

            ranked.append({
                "text": document,
                "score": score
            })

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    sources = ranked[:2]

    if sources:

        answer = " ".join(
            source["text"]
            for source in sources
        )

    else:

        answer = "No relevant information found."

    return {
        "answer": answer,
        "sources": sources
    }


# ==========================================
# RUN REGRESSION CHECK
# ==========================================

def run_regression_check(
    pipeline_fn: Callable,
    test_cases: list[dict],
    suite: RegressionSuite
):

    eval_cases = []

    for test_case in test_cases:

        result = pipeline_fn(
            test_case["question"]
        )

        context = "\n\n".join(
            source["text"]
            for source in result.get("sources", [])
        )

        eval_cases.append({
            "question": test_case["question"],
            "context": context or test_case.get(
                "context", ""
            ),
            "answer": result.get("answer", ""),
            "ground_truth": test_case.get(
                "ground_truth", ""
            )
        })

    current_results = run_eval_suite(
        eval_cases
    )

    if not suite._baseline:

        suite.save_baseline(current_results)

        print(
            "Baseline created. Run the test again "
            "to compare results."
        )

        return True

    regressions = suite.compare_to_baseline(
        current_results
    )

    if regressions:

        print("\nREGRESSIONS DETECTED:")

        for regression in regressions:

            print(
                f"{regression['metric']}: "
                f"{regression['baseline']:.3f} -> "
                f"{regression['current']:.3f} "
                f"(drop: {regression['drop']:.3f})"
            )

        return False

    print("\nNo regressions detected.")

    print(
        "Current scores:",
        current_results["summary"]
    )

    return True


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    suite = RegressionSuite()

    test_cases = [

        {
            "question": "What is Python?",
            "context": "Python is a programming language.",
            "ground_truth": "Python is a programming language."
        },

        {
            "question": "What is RAG?",
            "context": (
                "RAG means Retrieval-Augmented Generation."
            ),
            "ground_truth": (
                "RAG retrieves relevant information."
            )
        }

    ]

    success = run_regression_check(
        pipeline_fn=local_pipeline,
        test_cases=test_cases,
        suite=suite
    )

    print("\nRegression Test Status:", success)
