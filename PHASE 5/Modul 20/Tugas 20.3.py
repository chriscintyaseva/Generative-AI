
import time
import uuid
import json
import logging

from dataclasses import dataclass, field
from contextlib import contextmanager
from typing import Optional, Any

# ==========================================
# PHASE 5 - MODUL 20.3
# REQUEST TRACING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

log = logging.getLogger("tracer")


# ==========================================
# SPAN CLASS
# ==========================================

@dataclass
class Span:

    name: str

    trace_id: str

    span_id: str = field(
        default_factory=lambda: str(uuid.uuid4())[:8]
    )

    parent_id: Optional[str] = None

    start_time: float = field(
        default_factory=time.perf_counter
    )

    end_time: Optional[float] = None

    attributes: dict = field(default_factory=dict)

    events: list[dict] = field(default_factory=list)

    status: str = "ok"

    @property
    def duration_ms(self) -> float:

        if self.end_time is None:
            return 0.0

        return round(
            (self.end_time - self.start_time) * 1000,
            2
        )

    def set(self, key: str, value: Any):

        self.attributes[key] = value

    def event(self, name: str, **attrs):

        self.events.append({
            "name": name,
            "ts": time.perf_counter(),
            **attrs
        })

    def to_dict(self):

        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": self.attributes,
            "events": self.events
        }


# ==========================================
# TRACER CLASS
# ==========================================

class Tracer:

    def __init__(self):

        self._spans: list[Span] = []

    @contextmanager
    def span(
        self,
        name: str,
        trace_id: Optional[str] = None,
        parent_id: Optional[str] = None,
        **attrs
    ):

        tid = trace_id or str(uuid.uuid4())[:8]

        span = Span(
            name=name,
            trace_id=tid,
            parent_id=parent_id,
            attributes=dict(attrs)
        )

        try:

            yield span

        except Exception as error:

            span.status = "error"

            span.set(
                "error.message",
                str(error)
            )

            raise

        finally:

            span.end_time = time.perf_counter()

            self._spans.append(span)

            log.info(
                json.dumps(
                    span.to_dict(),
                    ensure_ascii=False
                )
            )

    def get_trace(self, trace_id: str):

        return [
            span
            for span in self._spans
            if span.trace_id == trace_id
        ]

    def get_all_spans(self):

        return [
            span.to_dict()
            for span in self._spans
        ]


tracer = Tracer()


# ==========================================
# LOCAL DOCUMENT RETRIEVER
# ==========================================

class LocalRetriever:

    def __init__(self):

        self.documents = [
            "Python is a programming language.",
            "FastAPI is a Python web framework.",
            "RAG means Retrieval-Augmented Generation.",
            "Machine learning enables computers to learn from data."
        ]

    def retrieve(self, question: str, k: int = 5):

        question_words = set(
            question.lower().split()
        )

        scored = []

        for document in self.documents:

            words = set(document.lower().split())

            score = len(
                question_words.intersection(words)
            )

            if score > 0:

                scored.append({
                    "text": document,
                    "score": score
                })

        scored.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return scored[:k]


# ==========================================
# LOCAL RESPONSE GENERATOR
# ==========================================

def local_generator(question, chunks):

    if not chunks:
        return "No relevant information found."

    return "\n".join(
        chunk["text"]
        for chunk in chunks
    )


# ==========================================
# TRACED RAG QUERY
# ==========================================

def traced_rag_query(
    question: str,
    retriever,
    generator
):

    trace_id = str(uuid.uuid4())[:8]

    with tracer.span(
        "rag_request",
        trace_id=trace_id,
        question=question[:80]
    ) as root:

        with tracer.span(
            "retrieve",
            trace_id=trace_id,
            parent_id=root.span_id
        ) as ret:

            chunks = retriever.retrieve(
                question,
                k=5
            )

            ret.set(
                "chunks_returned",
                len(chunks)
            )

            ret.set(
                "top_score",
                chunks[0]["score"] if chunks else 0
            )

        with tracer.span(
            "generate",
            trace_id=trace_id,
            parent_id=root.span_id
        ) as gen:

            answer = generator(
                question,
                chunks
            )

            gen.set(
                "answer_chars",
                len(answer)
            )

        root.set(
            "total_chunks",
            len(chunks)
        )

    return {
        "answer": answer,
        "trace_id": trace_id
    }


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    retriever = LocalRetriever()

    result = traced_rag_query(
        question="What is Python?",
        retriever=retriever,
        generator=local_generator
    )

    print("\nREQUEST RESULT")
    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))

    print("\nTRACE DETAILS")

    spans = tracer.get_trace(
        result["trace_id"]
    )

    for span in spans:

        print(
            json.dumps(
                span.to_dict(),
                indent=4,
                ensure_ascii=False
            )
        )
