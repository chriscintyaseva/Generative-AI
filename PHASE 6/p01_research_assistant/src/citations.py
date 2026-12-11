
import re

from src.retriever import RetrievedChunk


def extract_cited_sources(
    answer: str,
    chunks: list[RetrievedChunk]
) -> list[dict]:

    cited_indices = []

    for match in re.finditer(
        r"\[Source\s*(\d+)\]",
        answer
    ):

        index = int(match.group(1)) - 1

        if (
            0 <= index < len(chunks)
            and index not in cited_indices
        ):
            cited_indices.append(index)

    cited = []

    for index in cited_indices:

        chunk = chunks[index]

        cited.append({
            "number": index + 1,
            "source": chunk.source,
            "page": chunk.page,
            "score": chunk.score,
            "excerpt": (
                chunk.text[:200] + "..."
                if len(chunk.text) > 200
                else chunk.text
            )
        })

    return cited


def format_sources_for_display(
    cited: list[dict]
) -> str:

    if not cited:
        return ""

    lines = ["\n\n**Sources used:**"]

    for source in cited:

        page_info = (
            f", p. {source['page']}"
            if source.get("page")
            else ""
        )

        lines.append(
            f"- **[Source {source['number']}]** "
            f"{source['source']}{page_info} "
            f"(relevance: {source['score']:.2f})"
        )

    return "\n".join(lines)
