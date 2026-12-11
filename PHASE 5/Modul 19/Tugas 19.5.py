
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, Literal, AsyncGenerator
import json
import time
import asyncio

# ==========================================
# PHASE 5 - MODUL 19.5
# CHAT ENDPOINT WITH STREAMING
# ==========================================

app = FastAPI(
    title="Local Chat API",
    version="1.0.0"
)


# ==========================================
# REQUEST AND RESPONSE MODELS
# ==========================================

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    model: str = "local-rule-based"
    temperature: float = 0.7
    max_tokens: int = 1024
    system_prompt: Optional[str] = None
    stream: bool = False


class ChatResponse(BaseModel):
    response: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float


# ==========================================
# LOCAL AUTHENTICATION
# ==========================================

async def verify_api_key(
    x_api_key: str = Header(...)
):
    # Local demonstration key, not an external API key.
    if x_api_key != "dev-key-123":
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    return x_api_key


# ==========================================
# LOCAL RESPONSE GENERATOR
# ==========================================

def generate_response(message):

    text = message.lower()

    if any(word in text for word in ["hello", "hai", "halo"]):
        return "Hello! How can I help you?"

    elif "python" in text:
        return "Python is a programming language."

    elif "rag" in text:
        return "RAG stands for Retrieval-Augmented Generation."

    elif "memory" in text:
        return "Memory stores information from previous interactions."

    elif "help" in text:
        return "You can ask about Python, RAG, or memory."

    else:
        return (
            "This is a local response generated "
            "without an external AI service."
        )


# ==========================================
# NON-STREAMING CHAT ENDPOINT
# ==========================================

@app.post(
    "/chat",
    response_model=ChatResponse
)
async def chat(
    request: ChatRequest,
    api_key: str = Header(
        ...,
        alias="X-API-Key"
    )
):

    await verify_api_key(api_key)

    start = time.perf_counter()

    last_message = request.messages[-1].content

    response = generate_response(last_message)

    return ChatResponse(
        response=response,
        model=request.model,
        input_tokens=len(last_message.split()),
        output_tokens=len(response.split()),
        latency_ms=round(
            (time.perf_counter() - start) * 1000,
            2
        )
    )


# ==========================================
# STREAMING RESPONSE
# ==========================================

async def stream_chat_response(
    response: str
) -> AsyncGenerator[str, None]:

    try:
        words = response.split()

        for word in words:

            event = json.dumps({
                "type": "token",
                "content": word + " "
            })

            yield f"data: {event}\n\n"

            await asyncio.sleep(0.1)

        done_event = json.dumps({
            "type": "done",
            "message": "Completed"
        })

        yield f"data: {done_event}\n\n"

    except Exception as error:

        error_event = json.dumps({
            "type": "error",
            "detail": str(error)
        })

        yield f"data: {error_event}\n\n"


# ==========================================
# STREAMING CHAT ENDPOINT
# ==========================================

@app.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    api_key: str = Header(
        ...,
        alias="X-API-Key"
    )
):

    await verify_api_key(api_key)

    last_message = request.messages[-1].content

    response = generate_response(last_message)

    return StreamingResponse(
        stream_chat_response(response),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
async def root():

    return {
        "module": "19.5",
        "status": "running",
        "endpoints": [
            "/chat",
            "/chat/stream"
        ]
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
