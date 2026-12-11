
from dataclasses import dataclass

from src.indexer import ResearchIndex


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: int
    chunk_index: int
    score: float


class Retriever:
    """Local text retrieval over the ResearchIndex."""

    def __init__(self, index: ResearchIndex):
        self._index = index

    def retrieve(
        self,
        query: str,
        k: int = 6,
        source_filter: list[str] | None = None,
        min_score: float = 0.05
    ) -> list[RetrievedChunk]:

        if self._index.total_chunks == 0:
            return []

        if not query.strip():
            return []

        # Use the same local vectorizer as the index.
        query_vector = self._index._embed_texts([query])

        n_results = min(
            max(k * 2, k),
            self._index.total_chunks
        )

        query_kwargs = {
            "query_embeddings": query_vector,
            "n_results": n_results,
            "include": [
                "documents",
                "distances",
                "metadatas"
            ]
        }

        if source_filter:
            query_kwargs["where"] = {
                "source": {"$in": source_filter}
            }

        results = self._index._collection.query(
            **query_kwargs
        )

        retrieved = []

        documents = results["documents"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        for text, distance, metadata in zip(
            documents,
            distances,
            metadatas
        ):

            # Chroma cosine distance: 1 - cosine similarity.
            score = round(1.0 - float(distance), 4)

            if score >= min_score:

                retrieved.append(
                    RetrievedChunk(
                        text=text,
                        source=metadata["source"],
                        page=metadata.get("page", 0),
                        chunk_index=metadata.get(
                            "chunk_index", 0
                        ),
                        score=score
                    )
                )

        return sorted(
            retrieved,
            key=lambda chunk: chunk.score,
            reverse=True
        )[:k]
