
from pathlib import Path

import chromadb
import numpy as np

from sklearn.feature_extraction.text import HashingVectorizer

from src.ingestion import ingest_file


CHROMA_DIR = "data/chroma_db"


class ResearchIndex:
    """Manage a persistent local ChromaDB collection."""

    def __init__(self, persist_dir: str = CHROMA_DIR):

        Path(persist_dir).mkdir(
            parents=True,
            exist_ok=True
        )

        self._chroma = chromadb.PersistentClient(
            path=persist_dir
        )

        self._collection = (
            self._chroma.get_or_create_collection(
                name="research_docs",
                metadata={"hnsw:space": "cosine"}
            )
        )

        self._vectorizer = HashingVectorizer(
            n_features=384,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b"
        )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Create local hashing vectors."""

        vectors = self._vectorizer.transform(texts)

        return vectors.toarray().astype(
            np.float32
        ).tolist()

    def indexed_sources(self) -> list[str]:

        if self.total_chunks == 0:
            return []

        results = self._collection.get(
            include=["metadatas"]
        )

        return sorted({
            metadata["source"]
            for metadata in results["metadatas"]
        })

    def is_indexed(self, filename: str) -> bool:

        return filename in self.indexed_sources()

    def add_file(
        self,
        path: str,
        chunk_size: int = 800,
        overlap: int = 100,
        source_name: str | None = None
    ) -> int:

        chunks = ingest_file(
            path,
            chunk_size=chunk_size,
            overlap=overlap,
            source_name=source_name
        )

        if not chunks:
            return 0

        # Replace an existing document with the same filename.
        source = source_name or Path(path).name

        self.remove_file(source)

        texts = [chunk.text for chunk in chunks]

        embeddings = self._embed_texts(texts)

        ids = [chunk.doc_id for chunk in chunks]

        metadatas = [
            {
                "source": chunk.source,
                "page": chunk.page or 0,
                "chunk_index": chunk.chunk_index,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end
            }
            for chunk in chunks
        ]

        batch_size = 100

        for start in range(0, len(chunks), batch_size):

            end = start + batch_size

            self._collection.add(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end]
            )

        return len(chunks)

    def remove_file(self, filename: str) -> int:

        results = self._collection.get(
            where={"source": {"$eq": filename}},
            include=[]
        )

        ids = results["ids"]

        if ids:
            self._collection.delete(ids=ids)

        return len(ids)

    @property
    def total_chunks(self) -> int:

        return self._collection.count()
