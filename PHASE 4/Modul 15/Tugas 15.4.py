
from dataclasses import dataclass

from sklearn.feature_extraction.text import HashingVectorizer


# ==========================================================
# LOCAL EMBEDDING
# ==========================================================

# HARUS SAMA dengan konfigurasi di 15.3.py

vectorizer = HashingVectorizer(
    n_features=384,
    alternate_sign=False,
    norm="l2",
    ngram_range=(1, 2)
)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert texts into local numerical vectors."""

    if not texts:
        return []

    embeddings = vectorizer.transform(texts)

    return embeddings.toarray().tolist()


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
# RAG RETRIEVER
# ==========================================================

class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports vector search and metadata pre-filtering.
    """

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:

        """Convert query into a vector and return top-k results."""

        # Check whether the collection contains data
        total_chunks = self._collection.count()

        if total_chunks == 0:
            return []

        # Convert query into a local vector
        q_embedding = embed_texts([query])[0]

        query_kwargs = {
            "query_embeddings": [q_embedding],
            "n_results": min(k, total_chunks),
            "include": [
                "documents",
                "distances",
                "metadatas"
            ],
        }

        # Apply metadata filter if provided
        if metadata_filter:
            query_kwargs["where"] = metadata_filter

        # Search ChromaDB
        results = self._collection.query(**query_kwargs)

        chunks = []

        documents = results["documents"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        for text, dist, meta in zip(
            documents,
            distances,
            metadatas
        ):

            # ChromaDB cosine distance:
            # 0 = identical, 2 = opposite

            similarity = 1 - (dist / 2)

            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(similarity, 4),
                    metadata=meta,
                )
            )

        return sorted(
            chunks,
            key=lambda chunk: chunk.score,
            reverse=True
        )


# ==========================================================
# TESTING
# ==========================================================

if __name__ == "__main__":

    import chromadb

    from pathlib import Path

    print("RAG RETRIEVER - LOCAL VERSION")
    print("=" * 45)

    # Connect to the same database used in 15.3.py
    db_path = str(
        Path(__file__).resolve().parent / "chroma_db"
    )

    client = chromadb.PersistentClient(path=db_path)

    collection = client.get_or_create_collection(
        name="rag_index_local",
        metadata={"hnsw:space": "cosine"}
    )

    retriever = RAGRetriever(collection)

    print(f"\nTotal indexed chunks: {collection.count()}")

    # Search query
    query = "What is artificial intelligence?"

    print(f"\nSearch query: {query}")
    print("\nRetrieving relevant chunks...")

    results = retriever.retrieve(
        query=query,
        k=3
    )

    if not results:
        print("\nNo indexed chunks found.")
        print("Run 15.3.py first to index documents.")

    else:
        for i, chunk in enumerate(results, start=1):

            print(f"\nResult {i}")
            print("-" * 40)

            print(f"Document ID : {chunk.doc_id}")
            print(f"Chunk Index : {chunk.chunk_index}")
            print(f"Score       : {chunk.score}")
            print(f"Text        : {chunk.text}")
            print(f"Metadata    : {chunk.metadata}")

    print("\nRETRIEVAL COMPLETED")
