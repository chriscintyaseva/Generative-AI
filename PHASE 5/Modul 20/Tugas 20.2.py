
import logging
import json
import time
import sys
import uuid

from typing import Any
from fastapi import FastAPI, Request, Response

# ==========================================
# PHASE 5 - MODUL 20.2
# STRUCTURED LOGGING
# ==========================================

class JSONFormatter(logging.Formatter):

    def format(self, record: logging.LogRecord) -> str:

        base: dict[str, Any] = {
            "ts": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ",
                time.gmtime(record.created)
            ),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage()
        }

        if record.exc_info:
            base["exception"] = self.formatException(
                record.exc_info
            )

        skip = {
            "msg", "args", "levelname", "levelno",
            "pathname", "filename", "module",
            "exc_info", "exc_text", "stack_info",
            "lineno", "funcName", "created",
            "msecs", "relativeCreated", "thread",
            "threadName", "processName", "process",
            "name", "message", "taskName"
        }

        for key, value in record.__dict__.items():
            if key not in skip:
                try:
                    json.dumps(value)
                    base[key] = value
                except (TypeError, ValueError):
                    base[key] = str(value)

        return json.dumps(base, ensure_ascii=False)


# ==========================================
# LOGGING CONFIGURATION
# ==========================================

def configure_logging(level: str = "INFO"):

    handler = logging.StreamHandler(sys.stdout)

    handler.setFormatter(JSONFormatter())

    root = logging.getLogger()

    root.handlers = []
    root.addHandler(handler)

    root.setLevel(
        getattr(logging, level.upper(), logging.INFO)
    )


configure_logging()

log = logging.getLogger("ai_backend")


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Local AI Backend API",
    version="1.0.0"
)


# ==========================================
# REQUEST LOGGING MIDDLEWARE
# ==========================================

@app.middleware("http")
async def log_requests(
    request: Request,
    call_next
) -> Response:

    request_id = str(uuid.uuid4())[:8]

    start = time.perf_counter()

    log.info(
        "Request started",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path
        }
    )

    try:
        response = await call_next(request)

        elapsed = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(elapsed)

        log.info(
            "Request completed",
            extra={
                "request_id": request_id,
                "status_code": response.status_code,
                "latency_ms": elapsed
            }
        )

        return response

    except Exception:

        elapsed = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        log.exception(
            "Request failed",
            extra={
                "request_id": request_id,
                "latency_ms": elapsed
            }
        )

        raise


# ==========================================
# ENDPOINTS
# ==========================================

@app.get("/")
async def root():

    log.info("Root endpoint accessed")

    return {
        "module": "20.2",
        "application": "Local AI Backend API",
        "status": "running"
    }


@app.get("/test")
async def test():

    log.info(
        "Test endpoint accessed",
        extra={
            "event": "test_request"
        }
    )

    return {
        "message": "Structured logging is working"
    }


@app.get("/error")
async def error():

    log.warning(
        "This is a demonstration warning"
    )

    return {
        "message": "Warning log generated"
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
