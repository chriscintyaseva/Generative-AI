
from dataclasses import dataclass
from pathlib import Path

import chromadb

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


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


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float
    metadata: dict


# ==========================================================
# LOCAL EMBEDDING
# Must match the configuration in 15.3.py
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
# LOCAL CHUNKING
# ==========================================================

def fixed_char_chunk(
    text: str,
    doc_id: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> list[Chunk]:

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")

    chunks = []
    start = 0
    index = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        chunks.append(
            Chunk(doc_id, index, text[start:end], start, end)
        )

        index += 1
        start += chunk_size - overlap

    return chunks


def sentence_chunk(
    text: str,
    doc_id: str,
    max_chars: int = 500
) -> list[Chunk]:

    import re

    chunks = []
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    current_text = []
    current_start = 0
    current_length = 0
    index = 0

    for sentence in sentences:

        if not sentence:
            continue

        if current_text and current_length + len(sentence) + 1 > max_chars:

            chunk_text = " ".join(current_text)

            chunks.append(
                Chunk(
                    doc_id,
                    index,
                    chunk_text,
                    current_start,
                    current_start + len(chunk_text)
                )
            )

            current_start += current_length + 1
            index += 1
            current_text = []
            current_length = 0

        current_text.append(sentence)
        current_length += len(sentence) + 1

    if current_text:

        chunk_text = " ".join(current_text)

        chunks.append(
            Chunk(
                doc_id,
                index,
                chunk_text,
                current_start,
                current_start + len(chunk_text)
            )
        )

    return chunks


def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> list[Chunk]:

    # Simple recursive-style separator splitting
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")

    separators = ["\n\n", "\n", ". ", " ", ""]
    pieces = [text]

    for separator in separators:

        if all(len(piece) <= chunk_size for piece in pieces):
            break

        new_pieces = []

        for piece in pieces:

            if len(piece) <= chunk_size:
                new_pieces.append(piece)
            elif separator:
                new_pieces.extend(piece.split(separator))
            else:
                new_pieces.extend(
                    piece[i:i + chunk_size]
                    for i in range(0, len(piece), chunk_size)
                )

        pieces = [p for p in new_pieces if p]

    return fixed_char_chunk(
        text,
        doc_id,
        chunk_size,
        overlap
    )


# ==========================================================
# RAG INDEXER
# ==========================================================

class RAGIndexer:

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

    def index_chunks(self, chunks: list[Chunk]):

        new_chunks = []

        for chunk in chunks:

            chunk_id = (
                f"{chunk.doc_id}_chunk_{chunk.chunk_index}"
            )

            existing = self._collection.get(ids=[chunk_id])

            if not existing["ids"]:
                new_chunks.append((chunk_id, chunk))

        if not new_chunks:
            print("All chunks already indexed.")
            return

        texts = [c.text for _, c in new_chunks]
        embeddings = embed_texts(texts)

        self._collection.add(
            ids=[cid for cid, _ in new_chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "chunk_index": c.chunk_index,
                    "char_start": c.char_start,
                    "char_end": c.char_end
                }
                for _, c in new_chunks
            ]
        )

        print(f"Indexed {len(new_chunks)} chunks.")

    @property
    def collection(self):
        return self._collection


# ==========================================================
# RAG RETRIEVER
# ==========================================================

class RAGRetriever:

    def __init__(self, collection):
        self._collection = collection

    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None
    ) -> list[RetrievedChunk]:

        total = self._collection.count()

        if total == 0:
            return []

        kwargs = {
            "query_embeddings": embed_texts([query]),
            "n_results": min(k, total),
            "include": ["documents", "distances", "metadatas"]
        }

        if metadata_filter:
            kwargs["where"] = metadata_filter

        results = self._collection.query(**kwargs)

        chunks = []

        for text, distance, metadata in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0]
        ):

            chunks.append(
                RetrievedChunk(
                    text=text,
                    doc_id=metadata.get("doc_id", ""),
                    chunk_index=metadata.get("chunk_index", 0),
                    score=round(1 - distance / 2, 4),
                    metadata=metadata
                )
            )

        return sorted(
            chunks,
            key=lambda c: c.score,
            reverse=True
        )


# ==========================================================
# LOCAL RERANKING
# ==========================================================

def local_rerank(
    query: str,
    chunks: list[RetrievedChunk],
    top_k: int = 3
) -> list[RetrievedChunk]:

    if not chunks:
        return []

    documents = [query] + [c.text for c in chunks]

    vectorizer_tfidf = TfidfVectorizer(
        ngram_range=(1, 2)
    )

    try:
        matrix = vectorizer_tfidf.fit_transform(documents)
    except ValueError:
        return chunks[:top_k]

    scores = cosine_similarity(
        matrix[0:1],
        matrix[1:]
    )[0]

    for chunk, score in zip(chunks, scores):
        chunk.score = round(float(score), 4)

    return sorted(
        chunks,
        key=lambda c: c.score,
        reverse=True
    )[:top_k]


def retrieve_and_rerank(
    query: str,
    retriever,
    first_pass_k: int = 10,
    final_k: int = 3
) -> list[RetrievedChunk]:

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
# RAG PROMPT BUILDER
# ==========================================================

@dataclass
class RAGPromptBuilder:

    system_template: str = (
        "Answer using ONLY the provided context. "
        "If there is insufficient information, say so. "
        "Do not make up facts."
    )

    max_context_chars: int = 8000

    def build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        min_score: float = 0.3
    ) -> tuple[str, str]:

        relevant = [
            c for c in chunks
            if c.score >= min_score
        ]

        context_parts = []
        total_chars = 0

        for i, chunk in enumerate(relevant):

            block = (
                f"[Source {i + 1}: {chunk.doc_id}, "
                f"chunk {chunk.chunk_index}]\n{chunk.text}"
            )

            if total_chars + len(block) > self.max_context_chars:
                break

            context_parts.append(block)
            total_chars += len(block)

        context = (
            "\n\n---\n\n".join(context_parts)
            if context_parts
            else "No relevant context found."
        )

        user_message = (
            f"Context:\n{context}\n\n"
            f"---\nQuestion: {query}"
        )

        return self.system_template, user_message


# ==========================================================
# COMPLETE RAG PIPELINE
# ==========================================================

class RAGPipeline:
    """
    Complete local RAG pipeline:
    index -> retrieve -> rerank -> build prompt.

    No external LLM generation is used.
    """

    def __init__(
        self,
        indexer: RAGIndexer,
        retriever: RAGRetriever,
        use_reranking: bool = False,
        first_pass_k: int = 10,
        final_k: int = 3
    ):

        self.indexer = indexer
        self.retriever = retriever
        self.prompt_builder = RAGPromptBuilder()

        self.use_reranking = use_reranking
        self.first_pass_k = first_pass_k
        self.final_k = final_k

    def add_documents(
        self,
        texts: list[str],
        doc_ids: list[str],
        strategy: str = "recursive",
        **chunk_kwargs
    ) -> None:

        """Chunk, vectorize, and index documents."""

        if len(texts) != len(doc_ids):
            raise ValueError(
                "texts and doc_ids must have the same length."
            )

        all_chunks = []

        for text, doc_id in zip(texts, doc_ids):

            if strategy == "fixed":

                chunks = fixed_char_chunk(
                    text, doc_id, **chunk_kwargs
                )

            elif strategy == "sentence":

                chunks = sentence_chunk(
                    text, doc_id, **chunk_kwargs
                )

            else:

                chunks = recursive_split(
                    text, doc_id, **chunk_kwargs
                )

            all_chunks.extend(chunks)

        self.indexer.index_chunks(all_chunks)

    def query(
        self,
        question: str,
        metadata_filter: dict | None = None
    ) -> dict:

        """Retrieve, optionally rerank, and build a grounded context."""

        # 1. Retrieve
        if self.use_reranking:

            chunks = retrieve_and_rerank(
                question,
                self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k
            )

        else:

            chunks = self.retriever.retrieve(
                question,
                k=self.final_k,
                metadata_filter=metadata_filter
            )

        # 2. Build prompt
        system, user = self.prompt_builder.build(
            question,
            chunks
        )

        # 3. No LLM generation:
        # Return retrieved context for inspection.
        return {
            "question": question,
            "answer": (
                "Local retrieval completed. "
                "No LLM generation is configured."
            ),
            "system_prompt": system,
            "user_message": user,
            "sources": [
                {
                    "doc_id": c.doc_id,
                    "chunk_index": c.chunk_index,
                    "score": c.score
                }
                for c in chunks
            ],
            "chunks_used": len(chunks)
        }


# ==========================================================
# TESTING
# ==========================================================

if __name__ == "__main__":

    print("COMPLETE LOCAL RAG PIPELINE")
    print("=" * 50)

    indexer = RAGIndexer(
        collection_name="rag_index_local"
    )

    retriever = RAGRetriever(
        indexer.collection
    )

    pipeline = RAGPipeline(
        indexer=indexer,
        retriever=retriever,
        use_reranking=True,
        first_pass_k=10,
        final_k=3
    )

    # Sample documents
    documents = [
        (
            "Retrieval Augmented Generation (RAG) combines "
            "information retrieval with language generation. "
            "It retrieves relevant documents to provide context."
        ),
        (
            "Chunking divides long documents into smaller "
            "text segments. These segments can be indexed "
            "and retrieved independently."
        ),
        (
            "Vector databases store numerical representations "
            "of text and support similarity search."
        )
    ]

    document_ids = [
        "rag_guide",
        "chunking_guide",
        "vector_guide"
    ]

    # Add documents
    print("\n[1] Adding documents...")

    pipeline.add_documents(
        texts=documents,
        doc_ids=document_ids,
        strategy="recursive",
        chunk_size=200,
        overlap=30
    )

    # Query pipeline
    print("\n[2] Running RAG query...")

    result = pipeline.query(
        "How does RAG use retrieved documents?"
    )

    print("\nQuestion:")
    print(result["question"])

    print("\nAnswer:")
    print(result["answer"])

    print("\nSources:")

    for source in result["sources"]:
        print(source)

    print("\nChunks used:")
    print(result["chunks_used"])

    print("\nGenerated prompt preview:")
    print(result["user_message"][:1000])

    print("\nRAG PIPELINE COMPLETED")
