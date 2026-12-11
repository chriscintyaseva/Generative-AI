
import re
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    chunk_index: int
    score: float = 0.0
    metadata: dict = None


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())


def extract_follow_up_queries(
    original_question: str,
    retrieved_context: str,
    answer_so_far: str = ""
) -> list[str]:
    """
    Membuat satu pencarian lanjutan menggunakan kata penting
    dari pertanyaan dan konteks yang telah ditemukan.

    Ini adalah query expansion berbasis aturan,
    bukan keputusan reasoning dari LLM.
    """

    stopwords = {
        "apa", "siapa", "kapan", "dimana", "mengapa", "bagaimana",
        "yang", "dan", "atau", "di", "ke", "dari", "untuk",
        "dengan", "pada", "dalam", "adalah", "itu", "ini",
        "the", "is", "are", "what", "who", "when", "where",
        "why", "how", "and", "or", "of", "to", "in", "for",
        "with", "a", "an"
    }

    question_terms = [
        word for word in tokenize(original_question)
        if word not in stopwords and len(word) > 2
    ]

    context_terms = [
        word for word in tokenize(retrieved_context)
        if word not in stopwords and len(word) > 2
    ]

    question_set = set(question_terms)

    # Mengambil istilah dari konteks yang belum muncul
    # dalam pertanyaan awal.
    new_terms = []

    for word in context_terms:
        if word not in question_set and word not in new_terms:
            new_terms.append(word)

    if not new_terms:
        return []

    follow_up = " ".join(question_terms[:5] + new_terms[:3])

    return [follow_up] if follow_up.strip() else []


def multi_hop_rag(
    question: str,
    retriever,
    max_hops: int = 3,
    k_per_hop: int = 3
) -> dict:
    """
    Multi-hop retrieval lokal.

    Hop 1: mencari berdasarkan pertanyaan awal.
    Hop berikutnya: menggunakan query hasil perluasan kata.
    """

    all_chunks = []
    seen_ids = set()
    queries_used = [question]

    for hop in range(max_hops):
        current_query = queries_used[-1]

        new_chunks = retriever.retrieve(
            current_query,
            k=k_per_hop
        )

        for chunk in new_chunks:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"

            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append(chunk)

        # Tidak perlu membuat query lanjutan
        # jika sudah mencapai hop terakhir.
        if hop == max_hops - 1:
            break

        context_so_far = "\n\n".join(
            chunk.text for chunk in all_chunks
        )

        follow_ups = extract_follow_up_queries(
            original_question=question,
            retrieved_context=context_so_far[:2000]
        )

        if not follow_ups:
            break

        next_query = follow_ups[0]

        # Menghindari pencarian query yang sama.
        if next_query in queries_used:
            break

        queries_used.append(next_query)

        print(
            f"Hop {hop + 2}: searching for '{next_query}'"
        )

    return {
        "chunks": all_chunks,
        "hops": len(queries_used),
        "queries_used": queries_used
    }


# ==========================================
# RETRIEVER LOKAL UNTUK TESTING
# ==========================================

class SimpleRetriever:

    def __init__(self, chunks):
        self.chunks = chunks

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2)
        )

        self.matrix = self.vectorizer.fit_transform(
            [chunk.text for chunk in chunks]
        )

    def retrieve(self, query, k=3):
        query_vector = self.vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector,
            self.matrix
        )[0]

        top_indices = scores.argsort()[::-1][:k]

        results = []

        for index in top_indices:
            chunk = self.chunks[int(index)]

            results.append(
                RetrievedChunk(
                    text=chunk.text,
                    doc_id=chunk.doc_id,
                    chunk_index=chunk.chunk_index,
                    score=float(scores[index]),
                    metadata=chunk.metadata or {}
                )
            )

        return results


# ==========================================
# TESTING
# ==========================================

sample_chunks = [
    RetrievedChunk(
        text="RAG combines information retrieval with text generation.",
        doc_id="doc1",
        chunk_index=0
    ),
    RetrievedChunk(
        text="BM25 ranks documents using term frequency and inverse document frequency.",
        doc_id="doc2",
        chunk_index=0
    ),
    RetrievedChunk(
        text="Vector search compares text representations using similarity scores.",
        doc_id="doc3",
        chunk_index=0
    ),
    RetrievedChunk(
        text="Hybrid retrieval combines BM25 and vector search.",
        doc_id="doc4",
        chunk_index=0
    ),
    RetrievedChunk(
        text="Multi-hop retrieval performs multiple searches to collect related information.",
        doc_id="doc5",
        chunk_index=0
    )
]

retriever = SimpleRetriever(sample_chunks)

question = "How does hybrid retrieval combine different search methods?"

result = multi_hop_rag(
    question=question,
    retriever=retriever,
    max_hops=3,
    k_per_hop=2
)

print("\nMulti-Hop RAG Results:")
print("Total hops:", result["hops"])

print("\nQueries used:")

for query in result["queries_used"]:
    print("-", query)

print("\nRetrieved chunks:")

for chunk in result["chunks"]:
    print(f"[{chunk.doc_id}] {chunk.text}")
