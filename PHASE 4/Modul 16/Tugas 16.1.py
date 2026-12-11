
from dataclasses import dataclass

from sklearn.feature_extraction.text import HashingVectorizer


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
# LOCAL EMBEDDING
# Must match 15.3.py
# ==========================================================

vectorizer = HashingVectorizer(
    n_features=384,
    alternate_sign=False,
    norm="l2",
    ngram_range=(1, 2)
)


def embed_texts(texts: list[str]) -> list[list[float]]:

    if not texts:
        return []

    return vectorizer.transform(texts).toarray().tolist()


# ==========================================================
# LOCAL HYPOTHETICAL DOCUMENT
# ==========================================================

def generate_hypothetical_document(query: str) -> str:
    """
    Lightweight rule-based query expansion.

    This is NOT LLM-generated HyDE.
    It creates a search-oriented passage from the query.
    """

    query = query.strip()

    if not query:
        return ""

    hypothesis = (
        f"Information about {query}. "
        f"Explanation, definition, key concepts, "
        f"important details, examples, and related information "
        f"about {query}."
    )

    return hypothesis


# ==========================================================
# HYDE-STYLE RETRIEVAL
# ==========================================================

def hyde_retrieve(
    query: str,
    retriever,
    k: int = 5,
    use_both: bool = True,
) -> list[RetrievedChunk]:

    """
    Local query-expansion retrieval:

    1. Expand the original query.
    2. Embed the expanded query.
    3. Retrieve using the expanded query.
    4. Optionally retrieve using the original query.
    5. Merge unique results.
    """

    collection = retriever._collection

    total = collection.count()

    if total == 0:
        return []

    # Generate local hypothetical passage
    hypothesis = generate_hypothetical_document(query)

    print(f"Hypothesis: {hypothesis[:150]}...")

    # Embed expanded query
    h_embedding = embed_texts([hypothesis])[0]

    # Retrieve using expanded query
    h_results = collection.query(
        query_embeddings=[h_embedding],
        n_results=min(k, total),
        include=["documents", "distances", "metadatas"]
    )

    chunks = []
    seen_ids = set()

    def add_results(results):

        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0]
        ):

            chunk_id = (
                f"{meta.get('doc_id', '')}_"
                f"{meta.get('chunk_index', 0)}"
            )

            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)

            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4),
                    metadata=meta
                )
            )

    add_results(h_results)

    # Also retrieve using original query
    if use_both:

        q_embedding = embed_texts([query])[0]

        q_results = collection.query(
            query_embeddings=[q_embedding],
            n_results=min(k, total),
            include=["documents", "distances", "metadatas"]
        )

        add_results(q_results)

    return sorted(
        chunks,
        key=lambda c: c.score,
        reverse=True
    )[:k]


# ==========================================================
# TESTING
# ==========================================================

if __name__ == "__main__":

    import chromadb
    from pathlib import Path

    print("LOCAL QUERY EXPANSION RETRIEVAL")
    print("=" * 45)

    db_path = str(
        Path(__file__).resolve().parent / "chroma_db"
    )

    client = chromadb.PersistentClient(path=db_path)

    collection = client.get_or_create_collection(
        name="rag_index_local",
        metadata={"hnsw:space": "cosine"}
    )

    class SimpleRetriever:
        def __init__(self, collection):
            self._collection = collection

    retriever = SimpleRetriever(collection)

    query = "How does RAG retrieve documents?"

    print(f"\nOriginal query: {query}")

    results = hyde_retrieve(
        query=query,
        retriever=retriever,
        k=5,
        use_both=True
    )

    print("\nRetrieved results:")

    for i, chunk in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("-" * 40)
        print(f"Document : {chunk.doc_id}")
        print(f"Chunk    : {chunk.chunk_index}")
        print(f"Score    : {chunk.score}")
        print(f"Text     : {chunk.text}")

    print("\nRETRIEVAL COMPLETED")
