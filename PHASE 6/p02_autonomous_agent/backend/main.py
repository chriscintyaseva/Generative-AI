
import asyncio
import json
import time

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from backend.models import (
    QueryRequest,
    QueryResponse,
    NoteResponse
)

from backend.agent import (
    run_agent,
    detect_tool_calls,
    execute_tool,
    build_final_answer
)

from backend.memory import (
    get_session_notes,
    get_conversation,
    save_message
)


@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.start_time = time.time()

    yield


app = FastAPI(
    title="Autonomous Agent API",
    version="1.0.0",
    description=(
        "Local rule-based autonomous agent "
        "with five tools and SQLite memory."
    ),
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# NORMAL QUERY ENDPOINT
# ==================================================

@app.post(
    "/agent/query",
    response_model=QueryResponse
)
async def agent_query(req: QueryRequest):

    start = time.perf_counter()

    result = await asyncio.to_thread(
        run_agent,
        req.query,
        req.session_id
    )

    latency = round(
        (time.perf_counter() - start) * 1000,
        2
    )

    return QueryResponse(
        answer=result["answer"],
        tool_calls=result["tool_calls"],
        iterations=result["iterations"],
        session_id=req.session_id,
        latency_ms=latency
    )


# ==================================================
# SSE STREAMING
# ==================================================

async def run_agent_stream(
    query: str,
    session_id: str
) -> AsyncGenerator[str, None]:

    def send_event(event_type: str, **data):

        payload = {
            "type": event_type,
            **data
        }

        return (
            f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        )

    # Read previous session context.
    history = get_conversation(
        session_id,
        limit=10
    )

    save_message(
        session_id,
        "user",
        query
    )

    yield send_event(
        "thinking",
        text="Analyzing the request and selecting tools."
    )

    await asyncio.sleep(0.1)

    calls = detect_tool_calls(query)

    tool_results = []

    for call in calls:

        tool_name = call["tool"]
        tool_input = dict(call["input"])

        yield send_event(
            "tool_call",
            tool=tool_name,
            input=tool_input
        )

        # Save the previous tool result if requested.
        if tool_name == "save_note":

            previous_results = [
                item["result"]
                for item in tool_results
            ]

            if previous_results:
                tool_input["content"] = (
                    "Result from previous tool:\n"
                    + "\n".join(previous_results)
                )
            else:
                tool_input["content"] = query

        result = await asyncio.to_thread(
            execute_tool,
            tool_name,
            tool_input,
            session_id
        )

        tool_results.append({
            "tool": tool_name,
            "input": tool_input,
            "result": result
        })

        yield send_event(
            "tool_result",
            tool=tool_name,
            content=result[:500]
        )

        await asyncio.sleep(0.1)

    answer = build_final_answer(
        query=query,
        tool_results=tool_results,
        previous_history=history
    )

    save_message(
        session_id,
        "assistant",
        answer
    )

    yield send_event(
        "done",
        answer=answer,
        iterations=len(tool_results),
        tool_calls=tool_results
    )


@app.post("/agent/query/stream")
async def agent_stream(req: QueryRequest):

    return StreamingResponse(
        run_agent_stream(
            req.query,
            req.session_id
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# ==================================================
# SESSION NOTES
# ==================================================

@app.get(
    "/agent/sessions/{session_id}/notes",
    response_model=NoteResponse
)
async def get_notes_endpoint(session_id: str):

    notes = get_session_notes(session_id)

    return NoteResponse(
        session_id=session_id,
        notes=notes
    )


# ==================================================
# SESSION HISTORY
# ==================================================

@app.get("/agent/sessions/{session_id}/history")
async def get_history_endpoint(session_id: str):

    history = get_conversation(
        session_id,
        limit=100
    )

    return {
        "session_id": session_id,
        "messages": history
    }


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/health")
async def health():

    return {
        "status": "ok",
        "uptime_s": round(
            time.time() - app.state.start_time,
            1
        )
    }
