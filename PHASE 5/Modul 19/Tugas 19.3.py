
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time
import logging

# ==========================================
# PHASE 5 - MODUL 19.3
# CORE APPLICATION
# ==========================================

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

log = logging.getLogger("ai_backend")


# ==========================================
# LIFESPAN: STARTUP AND SHUTDOWN
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Startup
    app.state.start_time = time.time()
    app.state.requests_total = 0
    app.state.requests_errored = 0

    log.info("Application started successfully")

    yield

    # Shutdown
    log.info("Application shut down cleanly")


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Local AI Backend API",
    version="1.0.0",
    description="Local backend application using FastAPI",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Authorization", "Content-Type"]
)


# ==========================================
# REQUEST TIMING MIDDLEWARE
# ==========================================

@app.middleware("http")
async def add_timing_header(request: Request, call_next):

    start = time.perf_counter()

    response = await call_next(request)

    elapsed = round(
        (time.perf_counter() - start) * 1000,
        2
    )

    response.headers["X-Process-Time-Ms"] = str(elapsed)

    request.app.state.requests_total += 1

    if response.status_code >= 500:
        request.app.state.requests_errored += 1

    return response


# ==========================================
# GLOBAL EXCEPTION HANDLER
# ==========================================

@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception
):

    log.error(
        "Unhandled exception on %s",
        request.url.path,
        exc_info=exc
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": "An unexpected error occurred."
        }
    )


# ==========================================
# ROOT ENDPOINT
# ==========================================

@app.get("/")
async def root():

    return {
        "application": "Local AI Backend API",
        "version": "1.0.0",
        "status": "running",
        "message": "Welcome to the local backend application"
    }


# ==========================================
# HEALTH ENDPOINT
# ==========================================

@app.get("/health")
async def health(request: Request):

    uptime = round(
        time.time() - request.app.state.start_time,
        2
    )

    return {
        "status": "ok",
        "uptime_seconds": uptime,
        "version": "1.0.0"
    }


# ==========================================
# METRICS ENDPOINT
# ==========================================

@app.get("/metrics")
async def metrics(request: Request):

    return {
        "requests_total": request.app.state.requests_total,
        "requests_errored": request.app.state.requests_errored,
        "uptime_seconds": round(
            time.time() - request.app.state.start_time,
            2
        )
    }


# ==========================================
# TEST ENDPOINT
# ==========================================

@app.get("/test")
async def test():

    return {
        "message": "FastAPI is working correctly",
        "result": "success"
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
