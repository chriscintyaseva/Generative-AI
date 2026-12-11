
import re
import numpy as np

from dataclasses import dataclass, field
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class HybridDocument:
    id: str
    text: str
    embedding: list[float] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridSearchEngine:
    """
    Hybrid retrieval menggunakan:
    1. BM25 untuk pencarian berdasarkan kata kunci.
    2. TF-IDF cosine similarity untuk pencarian berbasis kemiripan teks.

    alpha:
    1.0 = hanya pencarian TF-IDF
    0.0 = hanya pencarian BM25
    """

    def __init__(self, alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha harus berada antara 0.0 dan 1.0.")

        self.alpha = alpha
        self._docs = []
        self._bm25 = None
        self._vectorizer = None
        self._matrix = None

    def add_documents(self, docs: list[HybridDocument]) -> None:
        if not docs:
            raise ValueError("Dokumen tidak boleh kosong.")

        self._docs = docs

        # Membuat indeks BM25
        tokenized_docs = [tokenize(doc.text) for doc in docs]
        self._bm25 = BM25Okapi(tokenized_docs)

        # Membuat representasi TF-IDF
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2)
        )

        self._matrix = self._vectorizer.fit_transform(
            [doc.text for doc in docs]
        )

    def search(
        self,
        query: str,
        k: int = 5
    ) -> list[tuple[HybridDocument, float]]:

        if not self._docs or self._bm25 is None:
            raise RuntimeError("Belum ada dokumen yang diindeks.")

        # Skor BM25
        bm25_raw = np.array(
            self._bm25.get_scores(tokenize(query)),
            dtype=np.float32
        )

        bm25_max = bm25_raw.max()

        if bm25_max > 0:
            bm25_scores = bm25_raw / bm25_max
        else:
            bm25_scores = bm25_raw

        # Skor kemiripan TF-IDF
        query_vector = self._vectorizer.transform([query])

        tfidf_scores = cosine_similarity(
            query_vector,
            self._matrix
        )[0]

        # Kombinasi skor
        final_scores = (
            self.alpha * tfidf_scores
            + (1 - self.alpha) * bm25_scores
        )

        # Mengambil hasil dengan skor tertinggi
        top_indices = np.argsort(final_scores)[::-1][:k]

        return [
            (self._docs[int(i)], float(final_scores[i]))
            for i in top_indices
        ]


# ==========================================
# TESTING
# ==========================================

corpus_texts = [
    "RAG combines retrieval and generation for question answering.",
    "BM25 is a sparse retrieval algorithm based on term frequency.",
    "Vector databases store embeddings for similarity search.",
    "Hybrid search combines keyword matching with vector retrieval.",
    "Chunking splits documents into smaller pieces for retrieval."
]

docs = [
    HybridDocument(
        id=f"d{i}",
        text=text
    )
    for i, text in enumerate(corpus_texts)
]

engine = HybridSearchEngine(alpha=0.4)
engine.add_documents(docs)

query = "how to combine keyword and semantic search"

results = engine.search(query, k=3)

print("Hybrid Search Results:")

for doc, score in results:
    print(f"[{score:.4f}] {doc.id}: {doc.text}")
