
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================================
# RETRIEVED CHUNK
# ==========================================================

@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


# ==========================================================
# LOCAL RERANKING
# ==========================================================

def local_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3,
) -> list[RetrievedChunk]:

    """
    Rerank candidate chunks using local TF-IDF similarity.
    No API or external embedding model required.
    """

    if not chunks:
        return []

    # Prepare query and candidate texts
    documents = [
        query
    ] + [
        chunk.text for chunk in chunks
    ]

    # Convert texts into TF-IDF vectors
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        lowercase=True
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(documents)

    except ValueError:
        # Handle empty vocabulary
        return chunks[:top_k]

    # Calculate query-to-chunk similarity
    query_vector = tfidf_matrix[0:1]
    candidate_vectors = tfidf_matrix[1:]

    scores = cosine_similarity(
        query_vector,
        candidate_vectors
    )[0]

    # Apply scores and sort candidates
    scored = []

    for chunk, score in zip(chunks, scores):

        chunk.score = round(float(score), 4)

        scored.append(chunk)

    scored.sort(
        key=lambda item: item.score,
        reverse=True
    )

    return scored[:top_k]


# ==========================================================
# TWO-STAGE RETRIEVAL PIPELINE
# ==========================================================

def retrieve_and_rerank(
    query: str,
    retriever,
    first_pass_k: int = 10,
    final_k: int = 3,
) -> list[RetrievedChunk]:

    """
    Two-stage retrieval:
    1. Retrieve candidate chunks.
    2. Rerank candidates using local TF-IDF.
    """

    candidates = retriever.retrieve(
        query,
        k=first_pass_k
    )

    if len(candidates) <= final_k:
        return candidates

    return local_rerank(
        query,
        candidates,
        top_k=final_k
    )


# ==========================================================
# TESTING
# ==========================================================

if __name__ == "__main__":

    chunks = [
        RetrievedChunk(
            "RAG retrieves relevant documents during inference.",
            "guide",
            0,
            0.92,
            {}
        ),

        RetrievedChunk(
            "Chunking splits long documents into smaller pieces.",
            "guide",
            1,
            0.78,
            {}
        ),

        RetrievedChunk(
            "Python is a programming language.",
            "guide",
            2,
            0.65,
            {}
        ),

        RetrievedChunk(
            "Vector databases store numerical representations "
            "of text for similarity search.",
            "guide",
            3,
            0.81,
            {}
        ),
    ]

    query = "How does RAG retrieve relevant documents?"

    print("RAG LOCAL RERANKING")
    print("=" * 45)

    print(f"\nQuery: {query}")

    print("\n[1] Initial candidates:")

    for chunk in chunks:
        print(
            f"Chunk {chunk.chunk_index}: "
            f"{chunk.score}"
        )

    print("\n[2] Reranking candidates...")

    reranked = local_rerank(
        query=query,
        chunks=chunks,
        top_k=3
    )

    print("\n[3] Final reranked results:")

    for i, chunk in enumerate(reranked, start=1):

        print(f"\nRank {i}")
        print("-" * 40)
        print(f"Document ID : {chunk.doc_id}")
        print(f"Chunk Index : {chunk.chunk_index}")
        print(f"Score       : {chunk.score}")
        print(f"Text        : {chunk.text}")

    print("\nRERANKING COMPLETED")
