
import uuid
import time

from threading import Lock


jobs = {}

jobs_lock = Lock()


def create_job() -> str:

    job_id = str(uuid.uuid4())

    with jobs_lock:

        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": [],
            "result": None,
            "error": None,
            "created_at": time.time(),
            "completed_at": None
        }

    return job_id


def update_job(
    job_id: str,
    status: str = None,
    result=None,
    error: str = None
):

    with jobs_lock:

        job = jobs.get(job_id)

        if job is None:
            return

        if status is not None:
            job["status"] = status

        if result is not None:
            job["result"] = result

        if error is not None:
            job["error"] = error

        if status in ["completed", "failed"]:
            job["completed_at"] = time.time()


def add_progress(
    job_id: str,
    stage: str,
    message: str
):

    with jobs_lock:

        job = jobs.get(job_id)

        if job is None:
            return

        job["progress"].append({
            "stage": stage,
            "message": message,
            "timestamp": time.time()
        })


def get_job(job_id: str):

    with jobs_lock:

        job = jobs.get(job_id)

        if job is None:
            return None

        return {
            **job,
            "progress": list(job["progress"])
        }
