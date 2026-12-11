
from dataclasses import dataclass, field
from typing import Optional
import time


@dataclass
class Message:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)


class WindowMemory:
    """
    Menyimpan sejumlah pasangan pesan user dan assistant.
    Pesan paling lama akan dihapus ketika batas terlampaui.
    """

    def __init__(self, max_turns: int = 10):
        if max_turns < 1:
            raise ValueError("max_turns harus minimal 1.")

        self.max_turns = max_turns
        self._messages: list[Message] = []

    def add(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(
                f"role harus 'user' atau 'assistant', bukan {role!r}"
            )

        self._messages.append(
            Message(role=role, content=content)
        )

        max_messages = self.max_turns * 2

        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:]

    def get_messages(
        self,
        system_prompt: Optional[str] = None
    ) -> list[dict]:

        result = []

        if system_prompt:
            result.append({
                "role": "system",
                "content": system_prompt
            })

        result.extend(
            {
                "role": message.role,
                "content": message.content
            }
            for message in self._messages
        )

        return result

    def clear(self) -> None:
        self._messages.clear()

    def token_estimate(
        self,
        chars_per_token: float = 4.0
    ) -> int:

        if chars_per_token <= 0:
            raise ValueError("chars_per_token harus lebih dari 0.")

        total_chars = sum(
            len(message.content)
            for message in self._messages
        )

        return int(total_chars / chars_per_token)

    def __len__(self) -> int:
        return len(self._messages)

    def __repr__(self) -> str:
        return (
            f"WindowMemory("
            f"turns={len(self._messages) // 2}, "
            f"max={self.max_turns})"
        )


# ==========================================
# TESTING
# ==========================================

mem = WindowMemory(max_turns=3)

pairs = [
    ("user", "What is RAG?"),
    ("assistant", "RAG stands for Retrieval-Augmented Generation."),
    ("user", "How does it differ from fine-tuning?"),
    ("assistant", "Fine-tuning updates model weights; RAG retrieves information."),
    ("user", "Which should I use for customer support?"),
    ("assistant", "RAG is useful for frequently updated knowledge bases."),
    ("user", "What about costs?"),
    ("assistant", "RAG has retrieval costs, while fine-tuning has training costs.")
]

for role, content in pairs:
    mem.add(role, content)

print(repr(mem))

messages = mem.get_messages(
    system_prompt="You are a helpful AI assistant."
)

print(f"\nMessages stored: {len(mem)}")
print(f"API-ready messages: {len(messages)}")
print(f"Estimated tokens: {mem.token_estimate()}")

for message in messages:
    print(f"[{message['role']}] {message['content'][:60]}")

print("\nClearing memory...")
mem.clear()

print("Messages after clear:", len(mem))
