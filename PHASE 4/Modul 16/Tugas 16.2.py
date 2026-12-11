
from dataclasses import dataclass
from typing import Any
import re


# ==========================================================
# METADATA FILTER
# ==========================================================

@dataclass
class MetadataFilter:
    field: str
    operator: str
    value: Any


@dataclass
class ParsedQuery:
    semantic_query: str
    filters: list[MetadataFilter]
    explanation: str


# ==========================================================
# LOCAL SELF-QUERY PARSER
# ==========================================================

def self_query_parse(
    natural_language_query: str,
    available_metadata_fields: dict[str, str],
) -> ParsedQuery:

    """
    Parse a natural language query into:
    1. Semantic search query
    2. Metadata filters
    3. Explanation

    Uses local rules instead of an LLM.
    """

    query = natural_language_query.lower()

    filters = []
    extracted_terms = []

    # ------------------------------------------------------
    # YEAR EXTRACTION
    # ------------------------------------------------------

    year_match = re.search(
        r"\b(19|20)\d{2}\b",
        query
    )

    if year_match and "year" in available_metadata_fields:

        year = int(year_match.group())

        filters.append(
            MetadataFilter(
                field="year",
                operator="eq",
                value=year
            )
        )

        extracted_terms.append(year_match.group())

    # ------------------------------------------------------
    # LANGUAGE EXTRACTION
    # ------------------------------------------------------

    languages = [
        "python",
        "javascript",
        "rust",
        "java",
        "c++",
        "typescript"
    ]

    for language in languages:

        if (
            language in query
            and "language" in available_metadata_fields
        ):

            filters.append(
                MetadataFilter(
                    field="language",
                    operator="eq",
                    value=language
                )
            )

            extracted_terms.append(language)
            break

    # ------------------------------------------------------
    # CATEGORY EXTRACTION
    # ------------------------------------------------------

    categories = [
        "tutorial",
        "reference",
        "case_study",
        "benchmark"
    ]

    for category in categories:

        category_text = category.replace("_", " ")

        if (
            category_text in query
            and "category" in available_metadata_fields
        ):

            filters.append(
                MetadataFilter(
                    field="category",
                    operator="eq",
                    value=category
                )
            )

            extracted_terms.append(category_text)
            break

    # ------------------------------------------------------
    # DIFFICULTY EXTRACTION
    # ------------------------------------------------------

    difficulties = [
        "beginner",
        "intermediate",
        "advanced"
    ]

    for difficulty in difficulties:

        if (
            difficulty in query
            and "difficulty" in available_metadata_fields
        ):

            filters.append(
                MetadataFilter(
                    field="difficulty",
                    operator="eq",
                    value=difficulty
                )
            )

            extracted_terms.append(difficulty)
            break

    # ------------------------------------------------------
    # BUILD SEMANTIC QUERY
    # ------------------------------------------------------

    semantic_query = natural_language_query

    for term in extracted_terms:

        semantic_query = re.sub(
            re.escape(term),
            "",
            semantic_query,
            flags=re.IGNORECASE
        )

    # Remove common filter-related words
    stopwords = [
        "find",
        "from",
        "in",
        "about",
        "with",
        "for",
        "the",
        "and"
    ]

    words = semantic_query.split()

    semantic_query = " ".join(
        word for word in words
        if word.lower() not in stopwords
    ).strip()

    if not semantic_query:
        semantic_query = natural_language_query

    explanation = (
        f"Extracted {len(filters)} metadata filter(s)."
        if filters
        else "No metadata filters were detected."
    )

    return ParsedQuery(
        semantic_query=semantic_query,
        filters=filters,
        explanation=explanation
    )


# ==========================================================
# APPLY FILTERS TO CHROMADB
# ==========================================================

def apply_filters_to_chroma(
    filters: list[MetadataFilter]
) -> dict | None:

    """Convert metadata filters into ChromaDB where clauses."""

    if not filters:
        return None

    op_map = {
        "eq": "$eq",
        "ne": "$ne",
        "gt": "$gt",
        "gte": "$gte",
        "lt": "$lt",
        "lte": "$lte",
        "in": "$in"
    }

    conditions = []

    for f in filters:

        if f.operator not in op_map:
            raise ValueError(
                f"Unsupported operator: {f.operator}"
            )

        conditions.append(
            {
                f.field: {
                    op_map[f.operator]: f.value
                }
            }
        )

    if len(conditions) == 1:
        return conditions[0]

    return {
        "$and": conditions
    }


# ==========================================================
# TESTING
# ==========================================================

if __name__ == "__main__":

    METADATA_FIELDS = {
        "category": (
            "Document category: tutorial, reference, "
            "case_study, benchmark"
        ),
        "year": "Publication year as integer",
        "language": (
            "Programming language: python, javascript, "
            "rust, java, c++, typescript"
        ),
        "difficulty": (
            "Content difficulty: beginner, intermediate, advanced"
        )
    }

    queries = [
        "Find Python tutorials about RAG from 2024",
        "Advanced benchmarks comparing LLM retrieval methods",
        "Beginner introduction to vector databases"
    ]

    print("LOCAL SELF-QUERY RETRIEVAL")
    print("=" * 50)

    for query in queries:

        parsed = self_query_parse(
            query,
            METADATA_FIELDS
        )

        chroma_filter = apply_filters_to_chroma(
            parsed.filters
        )

        print(f"\nQuery: {query}")
        print(f"Semantic: {parsed.semantic_query}")
        print(f"Chroma filter: {chroma_filter}")
        print(f"Explanation: {parsed.explanation}")

    print("\nSELF-QUERY COMPLETED")
