
from dataclasses import dataclass, field
import re
import time


@dataclass
class Message:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)


class SummaryMemory:
    """
    Menyimpan pesan terbaru dan ringkasan percakapan lama.

    Ketika jumlah pesan melewati batas, pesan lama
    dikompresi menggunakan ekstraksi kalimat lokal.
    """

    def __init__(self, max_recent_turns: int = 6):
        if max_recent_turns < 1:
            raise ValueError("max_recent_turns harus minimal 1.")

        self.max_recent = max_recent_turns
        self._recent: list[Message] = []
        self._summary = ""

    def add(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError("Role harus user atau assistant.")

        self._recent.append(
            Message(role=role, content=content)
        )

        if len(self._recent) > self.max_recent * 2:
            to_compress = self._recent[:self.max_recent]
            self._recent = self._recent[self.max_recent:]

            new_summary = self._compress(to_compress)

            if self._summary and new_summary:
                self._summary += " " + new_summary
            elif new_summary:
                self._summary = new_summary

    def _compress(self, messages: list[Message]) -> str:
        """
        Membuat ringkasan ekstraktif berdasarkan kalimat.
        """

        important_words = {
            "menggunakan", "memilih", "membutuhkan",
            "berencana", "proyek", "sistem", "database",
            "model", "metode", "prefer", "use", "using",
            "project", "system", "database", "model",
            "method", "prefer", "need", "building"
        }

        selected_sentences = []

        for message in messages:
            sentences = re.split(
                r"(?<=[.!?])\s+",
                message.content.strip()
            )

            for sentence in sentences:
                words = set(
                    re.findall(r"\b\w+\b", sentence.lower())
                )

                if words.intersection(important_words):
                    selected_sentences.append(
                        f"{message.role.upper()}: {sentence.strip()}"
                    )

        # Jika tidak ada kalimat yang cocok, ambil pesan
        # yang paling informatif berdasarkan panjangnya.
        if not selected_sentences and messages:
            longest = max(
                messages,
                key=lambda message: len(message.content)
            )

            selected_sentences.append(
                f"{longest.role.upper()}: {longest.content}"
            )

        return " ".join(selected_sentences[:5])

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        result = []

        effective_system = system_prompt

        if self._summary:
            effective_system += (
                "\n\nConversation summary so far:\n"
                + self._summary
            )

        if effective_system.strip():
            result.append({
                "role": "system",
                "content": effective_system.strip()
            })

        result.extend(
            {
                "role": message.role,
                "content": message.content
            }
            for message in self._recent
        )

        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
            "summary": self._summary
        }


# ==========================================
# TESTING
# ==========================================

memory = SummaryMemory(max_recent_turns=2)

messages = [
    ("user", "I'm building a RAG system using Python."),
    ("assistant", "You can use ChromaDB as a local vector database."),
    ("user", "I prefer using local tools without external APIs."),
    ("assistant", "You can use TF-IDF for local text similarity."),
    ("user", "The project needs a retrieval system."),
    ("assistant", "A retrieval system can combine keyword and vector search."),
]

for role, content in messages:
    memory.add(role, content)

print("Summary Memory Statistics:")
print(memory.stats())

print("\nMessages ready for context:")

for message in memory.get_messages(
    system_prompt="You are a helpful assistant."
):
    print(f"[{message['role']}] {message['content']}")
