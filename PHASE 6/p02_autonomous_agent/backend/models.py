
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):

    query: str = Field(
        ...,
        min_length=1,
        max_length=10000
    )

    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=128
    )


class QueryResponse(BaseModel):

    answer: str

    tool_calls: list[dict]

    iterations: int

    session_id: str

    latency_ms: float


class NoteResponse(BaseModel):

    session_id: str

    notes: list[dict]
