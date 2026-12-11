
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request
from collections import defaultdict
import sqlite3
import time
import asyncio
from pathlib import Path

# ==========================================
# PHASE 5 - MODUL 19.7
# BACKGROUND TASKS AND RATE LIMITING
# ==========================================

app = FastAPI(
    title="Local Backend API",
    version="1.0.0"
)

DB_PATH = Path(__file__).parent / "interactions.db"


# ==========================================
# SQLITE LOGGING
# ==========================================

def log_to_db(
    session_id: str,
    query: str,
    response: str,
    tokens: int,
    latency_ms: float
):

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            session_id TEXT,
            query TEXT,
            response TEXT,
            tokens INTEGER,
            latency_ms REAL,
            timestamp REAL
        )
    """)

    conn.execute(
        """
        INSERT INTO logs
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            query,
            response[:500],
            tokens,
            latency_ms,
            time.time()
        )
    )

    conn.commit()
    conn.close()


# ==========================================
# RATE LIMITER
# ==========================================

class RateLimiter:

    def __init__(
        self,
        requests_per_minute: int = 60
    ):

        self.rpm = requests_per_minute

        self._buckets = defaultdict(list)

        self._lock = asyncio.Lock()

    async def check(self, key: str):

        async with self._lock:

            now = time.time()

            window = now - 60.0

            self._buckets[key] = [
                timestamp
                for timestamp in self._buckets[key]
                if timestamp > window
            ]

            if len(self._buckets[key]) >= self.rpm:

                oldest = self._buckets[key][0]

                retry_in = round(
                    60.0 - (now - oldest),
                    1
                )

                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded. Retry after {retry_in}s.",
                    headers={
                        "Retry-After": str(retry_in)
                    }
                )

            self._buckets[key].append(now)


rate_limiter = RateLimiter(
    requests_per_minute=60
)


# ==========================================
# RATE LIMIT DEPENDENCY
# ==========================================

async def rate_limit_dep(request: Request):

    key = request.client.host

    await rate_limiter.check(key)


# ==========================================
# CHAT ENDPOINT WITH BACKGROUND TASK
# ==========================================

@app.post("/chat")
async def chat(
    request: Request,
    background_tasks: BackgroundTasks,
    query: str
):

    start = time.perf_counter()

    await rate_limit_dep(request)

    response = (
        "Local response: " + query
    )

    latency = round(
        (time.perf_counter() - start) * 1000,
        2
    )

    background_tasks.add_task(
        log_to_db,
        "session-001",
        query,
        response,
        len(query.split()) + len(response.split()),
        latency
    )

    return {
        "query": query,
        "response": response,
        "latency_ms": latency,
        "logging": "scheduled"
    }


# ==========================================
# VIEW INTERACTION LOGS
# ==========================================

@app.get("/logs")
async def get_logs():

    if not DB_PATH.exists():
        return {
            "total": 0,
            "logs": []
        }

    conn = sqlite3.connect(DB_PATH)

    conn.row_factory = sqlite3.Row

    rows = conn.execute(
        "SELECT * FROM logs ORDER BY timestamp DESC"
    ).fetchall()

    conn.close()

    return {
        "total": len(rows),
        "logs": [dict(row) for row in rows]
    }


# ==========================================
# ROOT
# ==========================================

@app.get("/")
async def root():

    return {
        "module": "19.7",
        "status": "running",
        "features": [
            "Background Tasks",
            "SQLite Logging",
            "Rate Limiting"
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
