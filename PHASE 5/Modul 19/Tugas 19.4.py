
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal

# ==========================================
# PHASE 5 - MODUL 19.4
# REQUEST / RESPONSE MODELS
# ==========================================

app = FastAPI(
    title="Local AI Backend API",
    version="1.0.0"
)


# ==========================================
# REQUEST MODELS
# ==========================================

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(
        ...,
        min_length=1,
        max_length=100000
    )


class ChatRequest(BaseModel):
    messages: list[Message] = Field(
        ...,
        min_length=1,
        max_length=100
    )

    model: str = "local-rule-based"

    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0
    )

    max_tokens: int = Field(
        default=1024,
        ge=1,
        le=8192
    )

    system_prompt: Optional[str] = Field(
        default=None,
        max_length=10000
    )

    stream: bool = False

    session_id: Optional[str] = Field(
        default=None,
        max_length=128
    )

    @field_validator("model")
    @classmethod
    def validate_model(cls, value):
        allowed = {
            "local-rule-based",
            "local-tfidf"
        }

        if value not in allowed:
            raise ValueError(
                f"Model must be one of {allowed}"
            )

        return value


class RAGRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=5000
    )

    collection_name: str = "default"

    k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    use_reranking: bool = False

    metadata_filter: Optional[dict] = None


class EmbedRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=100
    )


# ==========================================
# RESPONSE MODELS
# ==========================================

class ChatResponse(BaseModel):
    response: str
    session_id: Optional[str]
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


class RAGResponse(BaseModel):
    answer: str
    sources: list[dict]
    chunks_used: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str


# ==========================================
# DEMONSTRATION ENDPOINTS
# ==========================================

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):

    import time

    start = time.perf_counter()

    last_message = request.messages[-1].content

    response = (
        "Local response: " + last_message
    )

    return ChatResponse(
        response=response,
        session_id=request.session_id,
        model=request.model,
        input_tokens=len(last_message.split()),
        output_tokens=len(response.split()),
        latency_ms=round(
            (time.perf_counter() - start) * 1000,
            2
        )
    )


@app.post("/embed")
async def embed(request: EmbedRequest):

    from sklearn.feature_extraction.text import HashingVectorizer

    vectorizer = HashingVectorizer(
        n_features=384,
        alternate_sign=False
    )

    vectors = vectorizer.transform(
        request.texts
    ).toarray().tolist()

    return {
        "total_texts": len(request.texts),
        "dimensions": 384,
        "embeddings": vectors
    }


@app.get("/health", response_model=HealthResponse)
async def health():

    return HealthResponse(
        status="ok",
        uptime_s=0,
        version="1.0.0"
    )


@app.get("/")
async def root():

    return {
        "module": "19.4",
        "status": "running",
        "message": "Request and Response Models"
    }


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
