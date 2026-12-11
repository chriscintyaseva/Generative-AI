
import re
from dataclasses import dataclass, field


@dataclass
class Entity:
    name: str
    type: str
    attributes: dict = field(default_factory=dict)

    def update(self, new_attributes: dict) -> None:
        self.attributes.update(new_attributes)

    def to_context_string(self) -> str:
        if not self.attributes:
            return f"{self.name} ({self.type})"

        attrs = "; ".join(
            f"{key}: {value}"
            for key, value in self.attributes.items()
        )

        return f"{self.name} ({self.type}) - {attrs}"


class EntityMemory:
    """
    Menyimpan fakta terstruktur tentang entitas.

    Ekstraksi dilakukan menggunakan pola teks sederhana,
    bukan model AI.
    """

    def __init__(self):
        self._entities: dict[str, Entity] = {}

    def _add_entity(
        self,
        name: str,
        entity_type: str,
        attributes: dict
    ) -> None:

        if name in self._entities:
            self._entities[name].update(attributes)
        else:
            self._entities[name] = Entity(
                name=name,
                type=entity_type,
                attributes=attributes
            )

    def extract_and_update(
        self,
        text: str,
        role: str
    ) -> list[str]:

        updated = []

        # Pola sederhana untuk mengenali nama setelah
        # frasa seperti "I'm working with".
        person_pattern = (
            r"(?:working with|meet|person named|nama saya)\s+"
            r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)"
        )

        for match in re.finditer(person_pattern, text):
            name = match.group(1).strip()

            self._add_entity(
                name,
                "PERSON",
                {"mentioned_in_role": role}
            )

            updated.append(name)

        # Mengenali organisasi setelah "company" atau "perusahaan".
        org_pattern = (
            r"(?:company|perusahaan)\s+"
            r"(?:named\s+)?"
            r"([A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)*)"
        )

        for match in re.finditer(org_pattern, text):
            name = match.group(1).strip()

            self._add_entity(
                name,
                "ORG",
                {"mentioned_in_role": role}
            )

            updated.append(name)

        # Mengenali teknologi yang disebutkan.
        technologies = [
            "LangChain",
            "ChromaDB",
            "Pinecone",
            "Weaviate",
            "Claude",
            "Python",
            "TensorFlow",
            "PyTorch"
        ]

        for technology in technologies:
            if re.search(
                rf"\b{re.escape(technology)}\b",
                text,
                re.IGNORECASE
            ):
                self._add_entity(
                    technology,
                    "PRODUCT",
                    {"category": "technology"}
                )

                updated.append(technology)

        # Mengambil informasi preferensi.
        preference_patterns = [
            r"prefers?\s+to\s+use\s+([^,.]+)",
            r"prefer(?:s)?\s+([^,.]+)",
            r"menggunakan\s+([^,.]+)"
        ]

        for pattern in preference_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                value = match.group(1).strip()

                if value:
                    self._add_entity(
                        "Conversation Preference",
                        "CONCEPT",
                        {"preference": value}
                    )

                    updated.append("Conversation Preference")

        return list(dict.fromkeys(updated))

    def get_relevant_context(self, text: str) -> str:
        if not self._entities:
            return ""

        mentioned = [
            name for name in self._entities
            if re.search(
                rf"\b{re.escape(name)}\b",
                text,
                re.IGNORECASE
            )
        ]

        if not mentioned:
            return ""

        lines = ["Known context:"]

        for name in mentioned:
            lines.append(
                " - " + self._entities[name].to_context_string()
            )

        return "\n".join(lines)

    def get_all_entities(self) -> list[Entity]:
        return list(self._entities.values())


# ==========================================
# TESTING
# ==========================================

memory = EntityMemory()

messages = [
    "I'm working with Alice Chen, our ML engineer. "
    "She's building a RAG system using LangChain and ChromaDB.",

    "Alice prefers to use Claude for generation and "
    "text-embedding-3-small for embeddings.",

    "Our company DataFlow AI focuses on enterprise RAG solutions."
]

for message in messages:
    updated = memory.extract_and_update(
        message,
        role="user"
    )

    print("Updated entities:", updated)

query = "What do we know about Alice Chen?"

context = memory.get_relevant_context(query)

print("\nEntity context:")
print(context)

print("\nAll stored entities:")

for entity in memory.get_all_entities():
    print(entity.to_context_string())
