
import re
import hashlib

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pdfplumber


@dataclass
class DocumentChunk:
    text: str
    source: str
    page: Optional[int]
    chunk_index: int
    char_start: int
    char_end: int
    doc_id: str = field(init=False)

    def __post_init__(self):
        unique_text = (
            f"{self.source}_{self.chunk_index}_{self.text}"
        )

        self.doc_id = hashlib.md5(
            unique_text.encode("utf-8")
        ).hexdigest()[:16]


def load_pdf(path: str | Path) -> list[tuple[str, int]]:
    """Extract text and page numbers from a PDF."""

    pages = []

    with pdfplumber.open(str(path)) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):

            text = page.extract_text() or ""
            text = text.strip()

            if text:
                pages.append((text, page_number))

    return pages


def load_text(path: str | Path) -> list[tuple[str, int]]:
    """Load TXT or Markdown as one page."""

    text = Path(path).read_text(
        encoding="utf-8",
        errors="ignore"
    ).strip()

    return [(text, 1)] if text else []


def chunk_page(
    text: str,
    source: str,
    page: int,
    start_index: int = 0,
    chunk_size: int = 800,
    overlap: int = 100
) -> list[DocumentChunk]:

    chunks = []

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n{2,}", text)
        if paragraph.strip()
    ]

    current = ""
    current_start = 0
    current_position = 0
    index = start_index

    for paragraph in paragraphs:

        candidate = (
            current + "\n\n" + paragraph
            if current else paragraph
        )

        if len(candidate) > chunk_size and current:

            chunks.append(
                DocumentChunk(
                    text=current.strip(),
                    source=source,
                    page=page,
                    chunk_index=index,
                    char_start=current_start,
                    char_end=current_start + len(current)
                )
            )

            index += 1

            overlap_text = (
                current[-overlap:]
                if overlap > 0
                else ""
            )

            current_start += max(
                0,
                len(current) - len(overlap_text)
            )

            current = (
                overlap_text + "\n\n" + paragraph
                if overlap_text else paragraph
            )

            # Handle paragraphs longer than chunk_size.
            while len(current) > chunk_size:

                piece = current[:chunk_size]

                chunks.append(
                    DocumentChunk(
                        text=piece.strip(),
                        source=source,
                        page=page,
                        chunk_index=index,
                        char_start=current_start,
                        char_end=current_start + len(piece)
                    )
                )

                index += 1

                step = max(1, chunk_size - overlap)

                current_start += step
                current = current[step:]

        else:
            current = candidate

        current_position = current_start + len(current)

    if current.strip():

        chunks.append(
            DocumentChunk(
                text=current.strip(),
                source=source,
                page=page,
                chunk_index=index,
                char_start=current_start,
                char_end=current_position
            )
        )

    return chunks


def ingest_file(
    path: str | Path,
    chunk_size: int = 800,
    overlap: int = 100,
    source_name: Optional[str] = None
) -> list[DocumentChunk]:

    path = Path(path)
    suffix = path.suffix.lower()

    source = source_name or path.name

    if suffix == ".pdf":
        pages = load_pdf(path)

    elif suffix in (".txt", ".md"):
        pages = load_text(path)

    else:
        raise ValueError(
            f"Unsupported file type: {suffix}. "
            "Use PDF, TXT, or MD."
        )

    all_chunks = []

    for text, page_number in pages:

        new_chunks = chunk_page(
            text=text,
            source=source,
            page=page_number,
            start_index=len(all_chunks),
            chunk_size=chunk_size,
            overlap=overlap
        )

        all_chunks.extend(new_chunks)

    return all_chunks
