
import re

from typing import Generator

from src.retriever import RetrievedChunk


STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk",
    "dengan", "pada", "adalah", "itu", "ini",
    "atau", "dalam", "apa", "bagaimana", "mengapa",
    "kapan", "siapa", "berapa", "apakah", "jelaskan",
    "the", "is", "are", "was", "were", "what",
    "how", "why", "when", "who", "where", "which",
    "and", "or", "of", "in", "on", "to", "for",
    "with", "about", "explain", "does", "do"
}


def tokenize(text: str) -> set[str]:

    words = re.findall(
        r"\b[\w]+\b",
        text.lower()
    )

    return {
        word for word in words
        if word not in STOPWORDS and len(word) > 1
    }


def build_context(
    chunks: list[RetrievedChunk]
) -> str:
    """Format retrieved chunks as numbered sources."""

    parts = []

    for index, chunk in enumerate(chunks, start=1):

        header = f"[Source {index}] {chunk.source}"

        if chunk.page:
            header += f", page {chunk.page}"

        parts.append(
            f"{header}\n{chunk.text}"
        )

    return "\n\n---\n\n".join(parts)


def extract_relevant_sentences(
    question: str,
    chunks: list[RetrievedChunk],
    max_sentences: int = 6
) -> list[dict]:

    query_terms = tokenize(question)

    candidates = []

    for source_number, chunk in enumerate(
        chunks,
        start=1
    ):

        sentences = re.split(
            r"(?<=[.!?])\s+|\n+",
            chunk.text
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if len(sentence) < 20:
                continue

            sentence_terms = tokenize(sentence)

            if not sentence_terms:
                continue

            overlap = query_terms.intersection(
                sentence_terms
            )

            if not overlap:
                continue

            # Lexical relevance score.
            relevance = (
                len(overlap) / max(len(query_terms), 1)
            )

            combined_score = (
                relevance * 0.7
                + chunk.score * 0.3
            )

            candidates.append({
                "text": sentence,
                "source_number": source_number,
                "score": combined_score,
                "source": chunk.source,
                "page": chunk.page
            })

    # Sort by relevance and remove duplicate sentences.
    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    selected = []
    seen = set()

    for candidate in candidates:

        normalized = candidate["text"].lower()

        if normalized in seen:
            continue

        seen.add(normalized)
        selected.append(candidate)

        if len(selected) >= max_sentences:
            break

    return selected


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict] | None = None
) -> str:

    if not chunks:
        return (
            "I don't have enough information to answer "
            "that from the provided documents."
        )

    selected = extract_relevant_sentences(
        question,
        chunks
    )

    if not selected:
        return (
            "I found related document sections, but "
            "could not identify a sentence that directly "
            "answers your question. Try using keywords "
            "that appear in the document."
        )

    answer_parts = [
        "Berdasarkan dokumen yang ditemukan:"
    ]

    for item in selected:

        citation = (
            f"[Source {item['source_number']}]"
        )

        answer_parts.append(
            f"- {item['text']} {citation}"
        )

    return "\n\n".join(answer_parts)


def stream_answer(
    question: str,
    chunks: list[RetrievedChunk],
    history: list[dict] | None = None,
    model: str | None = None,
    max_tokens: int = 1536,
    temperature: float = 0.3
) -> Generator[str, None, None]:
    """
    Stream locally extracted answer text.

    This is display streaming, not LLM token streaming.
    """

    answer = generate_answer(
        question=question,
        chunks=chunks,
        history=history
    )

    words = answer.split()

    for start in range(0, len(words), 10):

        piece = " ".join(
            words[start:start + 10]
        )

        if start > 0:
            piece = " " + piece

        yield piece
