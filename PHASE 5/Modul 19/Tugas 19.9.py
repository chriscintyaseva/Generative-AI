
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel
from typing import Literal
import json
import asyncio

# ==========================================
# PHASE 5 - MODUL 19.9
# RUNNING AND TESTING
# ==========================================

app = FastAPI(
    title="Local API Testing",
    version="1.0.0"
)


# ==========================================
# REQUEST MODEL
# ==========================================

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]
    model: str = "local-rule-based"


# ==========================================
# HEALTH ENDPOINT
# ==========================================

@app.get("/health")
async def health():

    return {
        "status": "ok",
        "version": "1.0.0"
    }


# ==========================================
# CHAT ENDPOINT
# ==========================================

@app.post("/chat")
async def chat(
    request: ChatRequest,
    x_api_key: str = Header(
        ...,
        alias="X-API-Key"
    )
):

    if x_api_key != "dev-key-123":
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    if request.model not in [
        "local-rule-based",
        "local-tfidf"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Invalid model"
        )

    last_message = request.messages[-1].content

    return {
        "response": "Local response: " + last_message,
        "model": request.model
    }


# ==========================================
# STREAMING ENDPOINT
# ==========================================

async def generate_stream():

    for number in range(1, 6):

        event = json.dumps({
            "type": "token",
            "content": str(number)
        })

        yield f"data: {event}\n\n"

        await asyncio.sleep(0.1)


@app.post("/chat/stream")
async def chat_stream():

    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream"
    )


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
async def root():

    return {
        "module": "19.9",
        "status": "running"
    }


# ==========================================
# TEST CLIENT
# ==========================================

client = TestClient(app)


def test_health():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "ok"


def test_chat_missing_auth():

    response = client.post(
        "/chat",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello"
                }
            ]
        }
    )

    assert response.status_code == 422


def test_chat_invalid_model():

    response = client.post(
        "/chat",
        headers={
            "X-API-Key": "dev-key-123"
        },
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello"
                }
            ],
            "model": "gpt-9000"
        }
    )

    assert response.status_code == 400


def test_chat_success():

    response = client.post(
        "/chat",
        headers={
            "X-API-Key": "dev-key-123"
        },
        json={
            "messages": [
                {
                    "role": "user",
                    "content": "Hello"
                }
            ],
            "model": "local-rule-based"
        }
    )

    assert response.status_code == 200

    assert "response" in response.json()


def test_streaming():

    response = client.post("/chat/stream")

    assert response.status_code == 200

    assert "text/event-stream" in response.headers[
        "content-type"
    ]


# ==========================================
# RUN TESTS
# ==========================================

if __name__ == "__main__":

    tests = [
        test_health,
        test_chat_missing_auth,
        test_chat_invalid_model,
        test_chat_success,
        test_streaming
    ]

    print("\nPHASE 5 - MODUL 19.9")
    print("RUNNING API TESTS\n")

    passed = 0

    for test in tests:

        try:
            test()

            print(f"[PASSED] {test.__name__}")

            passed += 1

        except Exception as error:

            print(f"[FAILED] {test.__name__}")
            print("Reason:", error)

    print("\n================================")
    print(f"Results: {passed}/{len(tests)} tests passed")
    print("================================")
