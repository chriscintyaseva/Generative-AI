
from dataclasses import dataclass
import re


# ============================================================
# PHASE 4 - MODULE 15
# RAG & MEMORY SYSTEMS
# TEXT CHUNKING METHODS
# ============================================================


# ------------------------------------------------------------
# STEP 1: CHUNK DATA STRUCTURE
# ------------------------------------------------------------

@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


# ------------------------------------------------------------
# STEP 2: FIXED-SIZE CHARACTER CHUNKING
# ------------------------------------------------------------

def fixed_char_chunk(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:

    """
    Split text into fixed-size character chunks with overlap.
    Fast and predictable, but may cut mid-sentence.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk_size.")

    chunks = []
    start = 0
    idx = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        chunks.append(Chunk(
            text=text[start:end],
            doc_id=doc_id,
            chunk_index=idx,
            char_start=start,
            char_end=end,
        ))

        idx += 1
        start += chunk_size - overlap

    return chunks


# ------------------------------------------------------------
# STEP 3: TEST FIXED-SIZE CHUNKING
# ------------------------------------------------------------

sample = "Large language models have changed AI. " * 20

chunks = fixed_char_chunk(
    sample,
    "doc_001",
    chunk_size=200,
    overlap=30
)

print("\n" + "=" * 60)
print("FIXED-SIZE CHARACTER CHUNKING")
print("=" * 60)

print(f"Fixed chunks: {len(chunks)}")
print(f"First: {chunks[0].text[:60]}...")
print(f"Last: {chunks[-1].text[:60]}...")


# ------------------------------------------------------------
# STEP 4: RECURSIVE CHARACTER TEXT SPLITTING
# ------------------------------------------------------------

def recursive_split(
    text: str,
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    separators: list[str] | None = None,
) -> list[Chunk]:

    """
    Split text on natural boundaries:
    paragraphs -> sentences -> words.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if overlap < 0:
        raise ValueError("Overlap cannot be negative.")

    if not text:
        return []

    if separators is None:
        separators = [
            "\n\n",
            "\n",
            ". ",
            "! ",
            "? ",
            " ",
            ""
        ]

    def _split(text, seps):

        if not seps or len(text) <= chunk_size:
            return [text]

        sep = seps[0]

        parts = text.split(sep) if sep else list(text)

        result = []
        current = ""

        for part in parts:

            candidate = (
                current + sep + part
            ) if current else part

            if len(candidate) > chunk_size and current:
                result.append(current)
                current = part
            else:
                current = candidate

        if current:
            result.append(current)

        final = []

        for chunk in result:

            if len(chunk) > chunk_size:
                final.extend(_split(chunk, seps[1:]))
            else:
                final.append(chunk)

        return final

    raw_chunks = _split(text, separators)

    # Add overlap from previous chunk
    chunks_with_overlap = []

    for i, chunk in enumerate(raw_chunks):

        if i > 0 and overlap > 0:

            prev = raw_chunks[i - 1]

            suffix = (
                prev[-overlap:]
                if len(prev) > overlap
                else prev
            )

            chunk = suffix + chunk

        chunks_with_overlap.append(chunk)

    return [
        Chunk(
            text=c,
            doc_id=doc_id,
            chunk_index=i,
            char_start=0,
            char_end=len(c)
        )
        for i, c in enumerate(chunks_with_overlap)
    ]


# ------------------------------------------------------------
# STEP 5: TEST RECURSIVE CHUNKING
# ------------------------------------------------------------

rag_text = """
RAG stands for Retrieval-Augmented Generation.
It combines a retriever and a generator. The retriever finds
relevant documents from a knowledge base. The generator uses
those documents to produce a grounded answer.

There are three main variants of RAG: naive RAG, advanced RAG,
and modular RAG. Each offers different trade-offs in complexity
and quality.
"""

chunks = recursive_split(
    rag_text.strip(),
    "rag_doc",
    chunk_size=150,
    overlap=20
)

print("\n" + "=" * 60)
print("RECURSIVE CHARACTER TEXT SPLITTING")
print("=" * 60)

for c in chunks:

    print(
        f"Chunk {c.chunk_index} "
        f"({len(c.text)} chars): "
        f"{c.text[:60]}..."
    )


# ------------------------------------------------------------
# STEP 6: SENTENCE-BASED CHUNKING
# ------------------------------------------------------------

def sentence_chunk(
    text: str,
    doc_id: str,
    sentences_per_chunk: int = 5,
    overlap_sentences: int = 1,
) -> list[Chunk]:

    """
    Group a fixed number of sentences per chunk.
    Best for prose and narrative documents.
    """

    if sentences_per_chunk <= 0:
        raise ValueError(
            "sentences_per_chunk must be greater than 0."
        )

    if overlap_sentences < 0 or overlap_sentences >= sentences_per_chunk:
        raise ValueError(
            "overlap_sentences must be smaller than sentences_per_chunk."
        )

    # Split text into sentences
    sentences = re.split(
        r'(?<=[.!?])\s+',
        text.strip()
    )

    sentences = [
        s.strip()
        for s in sentences
        if s.strip()
    ]

    chunks = []

    step = max(
        1,
        sentences_per_chunk - overlap_sentences
    )

    for i in range(0, len(sentences), step):

        batch = sentences[
            i:i + sentences_per_chunk
        ]

        text_chunk = " ".join(batch)

        chunks.append(Chunk(
            text=text_chunk,
            doc_id=doc_id,
            chunk_index=len(chunks),
            char_start=0,
            char_end=len(text_chunk),
        ))

    return chunks


# ------------------------------------------------------------
# STEP 7: TEST SENTENCE-BASED CHUNKING
# ------------------------------------------------------------

doc = """RAG is a powerful technique for grounding LLM answers.
It retrieves documents at inference time. Those documents are
injected into the context window. The model generates an answer
from the context. This avoids hallucination on factual questions.
It also allows the model to answer about recent events or private
data it was not trained on."""

chunks = sentence_chunk(
    doc,
    "rag_intro",
    sentences_per_chunk=3,
    overlap_sentences=1
)

print("\n" + "=" * 60)
print("SENTENCE-BASED CHUNKING")
print("=" * 60)

for c in chunks:

    print(
        f"Chunk {c.chunk_index}: "
        f"{c.text[:80]}..."
    )


# ------------------------------------------------------------
# STEP 8: COMPARE ALL CHUNKING METHODS
# ------------------------------------------------------------

sample_text = """
RAG is a powerful technique for grounding LLM answers.
It retrieves documents at inference time.
Those documents are injected into the context window.
The model generates an answer from the context.
This avoids hallucination on factual questions.
"""

fixed = fixed_char_chunk(
    sample_text,
    "doc_001",
    chunk_size=100,
    overlap=20
)

recursive = recursive_split(
    sample_text,
    "doc_001",
    chunk_size=100,
    overlap=20
)

sentence = sentence_chunk(
    sample_text,
    "doc_001",
    sentences_per_chunk=3,
    overlap_sentences=1
)

print("\n" + "=" * 60)
print("CHUNKING COMPARISON")
print("=" * 60)

print(f"Fixed-Size:     {len(fixed)} chunks")
print(f"Recursive:      {len(recursive)} chunks")
print(f"Sentence-Based: {len(sentence)} chunks")


# ------------------------------------------------------------
# STEP 9: DISPLAY CHUNK DETAILS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("CHUNK DETAILS")
print("=" * 60)

for method_name, method_chunks in [
    ("FIXED-SIZE", fixed),
    ("RECURSIVE", recursive),
    ("SENTENCE-BASED", sentence)
]:

    print(f"\n--- {method_name} ---")

    for chunk in method_chunks:

        print(f"\nDocument ID : {chunk.doc_id}")
        print(f"Chunk Index : {chunk.chunk_index}")
        print(f"Start       : {chunk.char_start}")
        print(f"End         : {chunk.char_end}")
        print(f"Text        : {chunk.text}")


# ------------------------------------------------------------
# STEP 10: SAVE RESULTS
# ------------------------------------------------------------

from pathlib import Path

output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

methods = {
    "fixed_size.txt": fixed,
    "recursive.txt": recursive,
    "sentence_based.txt": sentence
}

for filename, method_chunks in methods.items():

    with open(
        output_dir / filename,
        "w",
        encoding="utf-8"
    ) as file:

        for chunk in method_chunks:

            file.write(
                f"Document ID: {chunk.doc_id}\n"
                f"Chunk Index: {chunk.chunk_index}\n"
                f"Character Start: {chunk.char_start}\n"
                f"Character End: {chunk.char_end}\n"
                f"Text: {chunk.text}\n"
                f"{'-' * 50}\n"
            )

print("\n" + "=" * 60)
print("PROCESS COMPLETED")
print("=" * 60)

print("All chunking methods executed successfully.")
print("Results saved in the output folder.")
