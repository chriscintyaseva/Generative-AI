
import re
import json

from dataclasses import dataclass

# ==========================================
# PHASE 5 - MODUL 20.4
# LOCAL RAG EVALUATION
# ==========================================

@dataclass
class EvalScore:

    score: float

    reasoning: str

    passed: bool


# ==========================================
# TEXT PROCESSING
# ==========================================

def tokenize(text: str) -> set:

    return set(
        re.findall(
            r"\b[a-zA-Z0-9]+\b",
            text.lower()
        )
    )


def calculate_overlap(text_a: str, text_b: str):

    words_a = tokenize(text_a)

    words_b = tokenize(text_b)

    if not words_a:
        return 0.0

    return len(
        words_a.intersection(words_b)
    ) / len(words_a)


# ==========================================
# EVALUATION FUNCTIONS
# ==========================================

def eval_faithfulness(
    answer: str,
    context: str
) -> EvalScore:

    score = calculate_overlap(
        answer,
        context
    )

    return EvalScore(
        score=round(score, 3),
        reasoning=(
            "Measures how many answer terms "
            "are also present in the context."
        ),
        passed=score >= 0.7
    )


def eval_answer_relevance(
    question: str,
    answer: str
) -> EvalScore:

    score = calculate_overlap(
        question,
        answer
    )

    return EvalScore(
        score=round(score, 3),
        reasoning=(
            "Measures lexical overlap between "
            "the question and answer."
        ),
        passed=score >= 0.3
    )


def eval_hallucination(
    answer: str,
    context: str
) -> EvalScore:

    answer_words = tokenize(answer)

    context_words = tokenize(context)

    if not answer_words:

        score = 1.0

    else:

        unsupported = answer_words - context_words

        score = (
            1 - len(unsupported) / len(answer_words)
        )

    return EvalScore(
        score=round(score, 3),
        reasoning=(
            "Estimates unsupported vocabulary "
            "using context word matching."
        ),
        passed=score >= 0.7
    )


def eval_conciseness(
    question: str,
    answer: str,
    ideal_words: int = 100
) -> EvalScore:

    word_count = len(answer.split())

    ratio = min(
        ideal_words / max(word_count, 1),
        1.0
    )

    return EvalScore(
        score=round(ratio, 3),
        reasoning=(
            f"Answer contains {word_count} words. "
            f"Ideal length is {ideal_words} words."
        ),
        passed=ratio >= 0.7
    )


# ==========================================
# EVALUATION CASE
# ==========================================

@dataclass
class RAGEvalCase:

    question: str

    context: str

    answer: str

    ground_truth: str


# ==========================================
# RUN EVALUATION SUITE
# ==========================================

def run_eval_suite(
    cases: list[RAGEvalCase]
) -> dict:

    results = []

    for case in cases:

        result = {
            "question": case.question,

            "faithfulness": eval_faithfulness(
                case.answer,
                case.context
            ).score,

            "answer_relevance": eval_answer_relevance(
                case.question,
                case.answer
            ).score,

            "hallucination": eval_hallucination(
                case.answer,
                case.context
            ).score,

            "conciseness": eval_conciseness(
                case.question,
                case.answer
            ).score
        }

        results.append(result)

    metrics = [
        "faithfulness",
        "answer_relevance",
        "hallucination",
        "conciseness"
    ]

    if not results:

        return {
            "summary": {"n": 0},
            "results": []
        }

    summary = {
        metric: round(
            sum(result[metric] for result in results)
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
# SAMPLE DATA
# ==========================================

if __name__ == "__main__":

    cases = [

        RAGEvalCase(
            question="What is Python?",
            context=(
                "Python is a programming language "
                "used for software development."
            ),
            answer=(
                "Python is a programming language "
                "used for software development."
            ),
            ground_truth="Python is a programming language."
        ),

        RAGEvalCase(
            question="What is RAG?",
            context=(
                "RAG means Retrieval-Augmented Generation. "
                "It retrieves relevant documents."
            ),
            answer=(
                "RAG means Retrieval-Augmented Generation. "
                "It retrieves relevant documents."
            ),
            ground_truth=(
                "RAG retrieves relevant documents "
                "to support answer generation."
            )
        )

    ]

    evaluation = run_eval_suite(cases)

    print("\nEVALUATION SUMMARY")

    print(json.dumps(
        evaluation,
        indent=4,
        ensure_ascii=False
    ))
