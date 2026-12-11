
from fastapi import FastAPI, Request
from pydantic import BaseModel
import time
import os

# ==========================================
# PHASE 5 - MODUL 19.8
# HEALTH AND METRICS ENDPOINTS
# ==========================================

app = FastAPI(
    title="Local Backend Monitoring API",
    version="1.0.0"
)

app.state.start_time = time.time()
app.state.requests_total = 0
app.state.requests_errored = 0
app.state.tokens_total = 0


# ==========================================
# HEALTH RESPONSE MODEL
# ==========================================

class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str
    checks: dict


# ==========================================
# REQUEST COUNTER MIDDLEWARE
# ==========================================

@app.middleware("http")
async def count_requests(
    request: Request,
    call_next
):

    response = await call_next(request)

    request.app.state.requests_total += 1

    if response.status_code >= 500:
        request.app.state.requests_errored += 1

    return response


# ==========================================
# HEALTH ENDPOINT
# ==========================================

@app.get(
    "/health",
    response_model=HealthResponse
)
async def health(request: Request):

    uptime = round(
        time.time() - request.app.state.start_time,
        1
    )

    checks = {
        "application": "ok",
        "database": "not_configured",
        "external_ai": "disabled"
    }

    return HealthResponse(
        status="ok",
        uptime_s=uptime,
        version=os.environ.get(
            "APP_VERSION",
            "1.0.0"
        ),
        checks=checks
    )


# ==========================================
# METRICS ENDPOINT
# ==========================================

@app.get("/metrics")
async def metrics(request: Request):

    return {
        "uptime_seconds": round(
            time.time() - request.app.state.start_time,
            1
        ),
        "requests_total": request.app.state.requests_total,
        "requests_errored": request.app.state.requests_errored,
        "tokens_total": request.app.state.tokens_total
    }


# ==========================================
# TOKEN COUNTER DEMO
# ==========================================

@app.post("/metrics/tokens")
async def add_tokens(
    request: Request,
    tokens: int
):

    if tokens < 0:
        return {
            "error": "Token count cannot be negative."
        }

    request.app.state.tokens_total += tokens

    return {
        "tokens_added": tokens,
        "tokens_total": request.app.state.tokens_total
    }


# ==========================================
# ROOT
# ==========================================

@app.get("/")
async def root():

    return {
        "module": "19.8",
        "status": "running",
        "message": "Health and Metrics API"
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
