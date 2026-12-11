
from pathlib import Path
from dataclasses import dataclass

import chromadb
from sklearn.feature_extraction.text import HashingVectorizer


# ==========================================================
# CHUNK DATA STRUCTURE
# ==========================================================

@dataclass
class Chunk:
    doc_id: str
    chunk_index: int
    text: str
    char_start: int
    char_end: int


# ==========================================================
# LOCAL EMBEDDING
# ==========================================================

# Mengubah teks menjadi vektor tanpa API atau model eksternal.
# Jumlah fitur dibuat tetap agar kompatibel dengan ChromaDB.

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
# RAG INDEXING PIPELINE
# ==========================================================

class RAGIndexer:
    """
    Builds and manages a ChromaDB collection for RAG retrieval.

    Accepts pre-chunked Chunk objects, converts them into
    vectors locally, and stores them with metadata.
    """

    def __init__(
        self,
        collection_name: str,
        persist_dir: str | None = None
    ):

        if persist_dir is None:
            persist_dir = str(
                Path(__file__).resolve().parent / "chroma_db"
            )

        self._client = chromadb.PersistentClient(
            path=persist_dir
        )

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def index_chunks(
        self,
        chunks: list[Chunk],
        extra_metadata: dict | None = None
    ) -> None:
        """Convert and store chunks. Skips existing IDs."""

        new_chunks = []

        for chunk in chunks:

            chunk_id = (
                f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            )

            existing = self._collection.get(
                ids=[chunk_id]
            )

            if not existing["ids"]:
                new_chunks.append((chunk_id, chunk))

        if not new_chunks:
            print("All chunks already indexed.")
            return

        texts = [
            chunk.text
            for _, chunk in new_chunks
        ]

        embeddings = embed_texts(texts)

        ids = [
            chunk_id
            for chunk_id, _ in new_chunks
        ]

        metadatas = [
            {
                **(extra_metadata or {}),
                "doc_id": chunk.doc_id,
                "chunk_index": chunk.chunk_index,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end
            }
            for _, chunk in new_chunks
        ]

        self._collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(
            f"Indexed {len(new_chunks)} new chunks. "
            f"Total: {self._collection.count()}"
        )

    def delete_document(self, doc_id: str) -> None:
        """Remove all chunks belonging to a document."""

        results = self._collection.get(
            where={"doc_id": {"$eq": doc_id}}
        )

        if results["ids"]:

            self._collection.delete(
                ids=results["ids"]
            )

            print(
                f"Deleted {len(results['ids'])} chunks "
                f"for doc '{doc_id}'"
            )
        else:
            print(f"No chunks found for doc '{doc_id}'.")

    @property
    def count(self) -> int:
        return self._collection.count()


# ==========================================================
# TESTING
# ==========================================================

if __name__ == "__main__":

    print("RAG INDEXING PIPELINE - LOCAL VERSION")
    print("=" * 45)

    indexer = RAGIndexer(
        collection_name="rag_index_local"
    )

    sample_chunks = [
        Chunk(
            doc_id="document_001",
            chunk_index=0,
            text="Artificial intelligence enables computers to perform tasks.",
            char_start=0,
            char_end=63
        ),
        Chunk(
            doc_id="document_001",
            chunk_index=1,
            text="Machine learning is a branch of artificial intelligence.",
            char_start=64,
            char_end=121
        ),
        Chunk(
            doc_id="document_001",
            chunk_index=2,
            text="Deep learning uses neural networks to learn from data.",
            char_start=122,
            char_end=177
        )
    ]

    print("\n[1] Indexing documents...")

    indexer.index_chunks(
        sample_chunks,
        extra_metadata={"source": "sample"}
    )

    print("\n[2] Checking database...")
    print(f"Total indexed chunks: {indexer.count}")

    print("\n[3] Testing duplicate prevention...")

    indexer.index_chunks(sample_chunks)

    print(f"Total indexed chunks: {indexer.count}")

    print("\nRAG INDEXING COMPLETED")
