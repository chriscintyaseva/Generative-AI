
import time
import uuid
import shutil
from pathlib import Path
from typing import Optional

import chromadb
from sklearn.feature_extraction.text import HashingVectorizer


class VectorMemory:
    """
    Menyimpan percakapan sebagai representasi vektor lokal.

    HashingVectorizer digunakan sebagai alternatif embedding
    tanpa API dan tanpa mengunduh model.
    """

    def __init__(
        self,
        session_id: str,
        persist_dir: str = "vector_memory"
    ):
        self.session_id = session_id

        self.vectorizer = HashingVectorizer(
            n_features=384,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2)
        )

        self._client = chromadb.PersistentClient(
            path=persist_dir
        )

        safe_session = session_id.replace("-", "_")

        self._collection = self._client.get_or_create_collection(
            name=f"memory_{safe_session}",
            metadata={"hnsw:space": "cosine"}
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Mengubah teks menjadi vektor menggunakan HashingVectorizer.
        """

        vectors = self.vectorizer.transform(texts)

        return vectors.toarray().tolist()

    def add_turn(self, role: str, content: str) -> None:
        """
        Menyimpan satu pesan percakapan.
        """

        if role not in ("user", "assistant"):
            raise ValueError("Role harus user atau assistant.")

        embedding = self.embed([content])[0]

        self._collection.add(
            ids=[str(uuid.uuid4())],
            documents=[content],
            embeddings=[embedding],
            metadatas=[{
                "role": role,
                "session": self.session_id,
                "timestamp": time.time()
            }]
        )

    def recall(
        self,
        query: str,
        k: int = 5,
        role_filter: Optional[str] = None
    ) -> list[dict]:
        """
        Mengambil pesan terdahulu yang paling relevan.
        """

        if k < 1:
            return []

        n = min(k, self._collection.count())

        if n == 0:
            return []

        query_embedding = self.embed([query])[0]

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": n,
            "include": [
                "documents",
                "metadatas",
                "distances"
            ]
        }

        if role_filter:
            kwargs["where"] = {
                "role": {"$eq": role_filter}
            }

        results = self._collection.query(**kwargs)

        memories = []

        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            memories.append({
                "content": doc,
                "role": meta["role"],
                "timestamp": meta["timestamp"],
                "relevance": round(
                    max(0.0, 1.0 - distance / 2.0),
                    4
                )
            })

        return memories

    def get_relevant_context(
        self,
        current_query: str,
        k: int = 4
    ) -> str:
        """
        Membentuk konteks dari percakapan yang relevan.
        """

        memories = self.recall(current_query, k=k)

        if not memories:
            return ""

        # Mengurutkan kembali berdasarkan waktu.
        memories.sort(
            key=lambda memory: memory["timestamp"]
        )

        lines = ["Relevant conversation history:"]

        for memory in memories:
            lines.append(
                f"{memory['role'].upper()}: "
                f"{memory['content'][:120]}"
            )

        return "\n".join(lines)

    @property
    def size(self) -> int:
        return self._collection.count()


# ==========================================
# TESTING
# ==========================================

vm = VectorMemory(
    "session_test_001",
    persist_dir="vector_memory_test"
)

turns = [
    (
        "user",
        "I'm building a RAG system. What vector database should I use?"
    ),
    (
        "assistant",
        "For development, start with ChromaDB. "
        "For production, consider Pinecone or Weaviate."
    ),
    (
        "user",
        "What embedding method do you recommend?"
    ),
    (
        "assistant",
        "TF-IDF and HashingVectorizer are lightweight local alternatives."
    ),
    (
        "user",
        "How should I chunk my documents?"
    ),
    (
        "assistant",
        "Use recursive splitting with chunk size 512 and overlap 64."
    ),
    (
        "user",
        "What LLM should I use for generation?"
    ),
    (
        "assistant",
        "An LLM can generate answers using retrieved context."
    ),
    (
        "user",
        "I'm worried about hallucination."
    ),
    (
        "assistant",
        "Check whether generated answers are supported by retrieved context."
    )
]

for role, content in turns:
    vm.add_turn(role, content)

print(f"Stored {vm.size} messages.\n")

new_query = "Remind me what you said about vector databases?"

context = vm.get_relevant_context(
    new_query,
    k=3
)

print(context)

print("\nDirect recall results:")

for memory in vm.recall(new_query, k=3):
    print(
        f"[{memory['relevance']:.4f}] "
        f"[{memory['role']}] {memory['content']}"
    )

print("\nDatabase directory:", Path("vector_memory_test").resolve())
