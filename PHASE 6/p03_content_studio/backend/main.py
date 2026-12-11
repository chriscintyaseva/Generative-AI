
import asyncio
import json
import time

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.crew import (
    ContentBrief,
    run_content_pipeline
)

from backend.jobs import (
    create_job,
    update_job,
    add_progress,
    get_job
)


# ==================================================
# APPLICATION
# ==================================================

app = FastAPI(
    title="Multi-Agent Content Studio API",
    version="1.0.0",
    description=(
        "Local four-stage content production pipeline "
        "with asynchronous jobs and SSE progress updates."
    )
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==================================================
# REQUEST MODEL
# ==================================================

class ContentRequest(BaseModel):

    topic: str = Field(
        ...,
        min_length=3,
        max_length=200
    )

    primary_keyword: str = Field(
        ...,
        min_length=2,
        max_length=100
    )

    audience: str = Field(
        default="technical beginners",
        max_length=100
    )

    tone: str = Field(
        default="professional"
    )

    target_words: int = Field(
        default=800,
        ge=400,
        le=2000
    )

    reference_text: str = Field(
        default="",
        max_length=50000
    )


# ==================================================
# BACKGROUND PIPELINE
# ==================================================

def execute_content_job(
    job_id: str,
    request_data: dict
):

    try:

        update_job(
            job_id,
            status="running"
        )

        brief = ContentBrief(
            topic=request_data["topic"],
            audience=request_data["audience"],
            tone=request_data["tone"],
            target_words=request_data["target_words"],
            primary_keyword=request_data["primary_keyword"],
            reference_text=request_data.get(
                "reference_text",
                ""
            )
        )

        def progress_callback(stage, message):

            add_progress(
                job_id,
                stage,
                message
            )

        result = run_content_pipeline(
            brief,
            progress_callback=progress_callback
        )

        update_job(
            job_id,
            status="completed",
            result=result
        )

    except Exception as error:

        update_job(
            job_id,
            status="failed",
            error=str(error)
        )


# ==================================================
# CREATE CONTENT JOB
# ==================================================

@app.post(
    "/content/generate",
    status_code=202
)
async def generate_content(
    request: ContentRequest,
    background_tasks: BackgroundTasks
):

    job_id = create_job()

    background_tasks.add_task(
        execute_content_job,
        job_id,
        request.model_dump()
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "message": "Content production job created."
    }


# ==================================================
# GET JOB STATUS
# ==================================================

@app.get("/content/jobs/{job_id}")
async def get_job_status(job_id: str):

    job = get_job(job_id)

    if job is None:

        raise HTTPException(
            status_code=404,
            detail="Job not found."
        )

    return job


# ==================================================
# SERVER-SENT EVENTS
# ==================================================

async def event_generator(job_id: str):

    last_progress_index = 0

    while True:

        job = get_job(job_id)

        if job is None:

            payload = {
                "type": "error",
                "message": "Job not found."
            }

            yield (
                f"data: {json.dumps(payload)}\n\n"
            )

            break

        progress = job["progress"]

        # Send newly added progress events.
        while last_progress_index < len(progress):

            item = progress[last_progress_index]

            payload = {
                "type": "progress",
                "stage": item["stage"],
                "message": item["message"],
                "timestamp": item["timestamp"]
            }

            yield (
                f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            )

            last_progress_index += 1

        # Send completion.
        if job["status"] == "completed":

            payload = {
                "type": "done",
                "result": job["result"]
            }

            yield (
                f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            )

            break

        # Send error.
        if job["status"] == "failed":

            payload = {
                "type": "error",
                "message": job["error"]
            }

            yield (
                f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            )

            break

        await asyncio.sleep(0.5)


@app.get("/content/jobs/{job_id}/stream")
async def stream_job(job_id: str):

    job = get_job(job_id)

    if job is None:

        raise HTTPException(
            status_code=404,
            detail="Job not found."
        )

    return StreamingResponse(
        event_generator(job_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/health")
async def health():

    return {
        "status": "ok",
        "application": "Multi-Agent Content Studio",
        "version": "1.0.0"
    }
