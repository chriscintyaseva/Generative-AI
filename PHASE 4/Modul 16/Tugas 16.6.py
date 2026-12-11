
import re
from dataclasses import dataclass


@dataclass
class RAGEvalResult:
    question: str
    answer: str
    context: str
    ground_truth: str
    faithfulness: float
    answer_relevance: float
    context_recall: float
    context_precision: float


def tokenize(text: str) -> set[str]:
    """
    Mengubah teks menjadi kumpulan kata.
    """
    stopwords = {
        "yang", "dan", "atau", "di", "ke", "dari",
        "untuk", "dengan", "pada", "dalam", "adalah",
        "the", "and", "or", "is", "are", "of",
        "to", "in", "for", "with", "a", "an"
    }

    words = re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())

    return {
        word for word in words
        if word not in stopwords and len(word) > 2
    }


def calculate_overlap(reference: str, candidate: str) -> float:
    """
    Menghitung proporsi kata penting pada reference
    yang ditemukan dalam candidate.
    """

    reference_words = tokenize(reference)
    candidate_words = tokenize(candidate)

    if not reference_words:
        return 0.0

    matched_words = reference_words.intersection(candidate_words)

    return len(matched_words) / len(reference_words)


def evaluate_faithfulness(
    answer: str,
    context: str
) -> float:
    """
    Mengukur dukungan konteks terhadap kata-kata
    penting dalam jawaban.
    """

    return calculate_overlap(answer, context)


def evaluate_answer_relevance(
    question: str,
    answer: str
) -> float:
    """
    Mengukur kesesuaian kata penting antara
    pertanyaan dan jawaban.
    """

    return calculate_overlap(question, answer)


def evaluate_context_recall(
    context: str,
    ground_truth: str
) -> float:
    """
    Mengukur seberapa banyak kata penting dari
    ground truth ditemukan dalam konteks.
    """

    return calculate_overlap(ground_truth, context)


def evaluate_context_precision(
    question: str,
    contexts: list[str]
) -> float:
    """
    Mengukur proporsi konteks yang memiliki
    setidaknya satu kata penting yang sesuai
    dengan pertanyaan.
    """

    question_words = tokenize(question)

    if not contexts:
        return 0.0

    if not question_words:
        return 0.0

    relevant_count = 0

    for context in contexts:
        context_words = tokenize(context)

        if question_words.intersection(context_words):
            relevant_count += 1

    return relevant_count / len(contexts)


def evaluate_case(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str
) -> RAGEvalResult:

    combined_context = "\n\n".join(contexts)

    faithfulness = evaluate_faithfulness(
        answer,
        combined_context
    )

    answer_relevance = evaluate_answer_relevance(
        question,
        answer
    )

    context_recall = evaluate_context_recall(
        combined_context,
        ground_truth
    )

    context_precision = evaluate_context_precision(
        question,
        contexts
    )

    return RAGEvalResult(
        question=question,
        answer=answer,
        context=combined_context,
        ground_truth=ground_truth,
        faithfulness=faithfulness,
        answer_relevance=answer_relevance,
        context_recall=context_recall,
        context_precision=context_precision
    )


def print_eval_report(results: list[RAGEvalResult]) -> None:

    if not results:
        print("Tidak ada data evaluasi.")
        return

    metrics = [
        "faithfulness",
        "answer_relevance",
        "context_recall",
        "context_precision"
    ]

    print(
        f"{'Metric':<22}"
        f"{'Mean':>8}"
        f"{'Min':>8}"
        f"{'Max':>8}"
    )

    print("-" * 50)

    for metric in metrics:
        scores = [
            getattr(result, metric)
            for result in results
        ]

        mean_score = sum(scores) / len(scores)

        print(
            f"{metric:<22}"
            f"{mean_score:>8.3f}"
            f"{min(scores):>8.3f}"
            f"{max(scores):>8.3f}"
        )

    print(f"\nTotal evaluated: {len(results)} questions")


# ==========================================
# TESTING
# ==========================================

test_cases = [
    {
        "question": "What is RAG and how does it work?",
        "answer": (
            "RAG combines retrieval and generation. "
            "It retrieves relevant documents before generating an answer."
        ),
        "contexts": [
            "RAG combines information retrieval with text generation.",
            "The retrieval process finds relevant documents from a knowledge base."
        ],
        "ground_truth": (
            "RAG combines retrieval and generation. "
            "It retrieves relevant documents before generating an answer."
        )
    },
    {
        "question": "What is BM25 used for?",
        "answer": (
            "BM25 is a ranking algorithm used for keyword-based document retrieval."
        ),
        "contexts": [
            "BM25 ranks documents using term frequency and inverse document frequency.",
            "Keyword retrieval helps find documents containing relevant terms."
        ],
        "ground_truth": (
            "BM25 is a ranking algorithm for keyword-based document retrieval."
        )
    }
]

results = []

for case in test_cases:
    result = evaluate_case(
        question=case["question"],
        answer=case["answer"],
        contexts=case["contexts"],
        ground_truth=case["ground_truth"]
    )

    results.append(result)

print("RAG Evaluation Report")
print("=" * 50)

print_eval_report(results)

print("\nIndividual Results:")

for index, result in enumerate(results, start=1):
    print(f"\nTest Case {index}")
    print("Question:", result.question)
    print(f"Faithfulness: {result.faithfulness:.3f}")
    print(f"Answer Relevance: {result.answer_relevance:.3f}")
    print(f"Context Recall: {result.context_recall:.3f}")
    print(f"Context Precision: {result.context_precision:.3f}")
