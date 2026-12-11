
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import time

# ==========================================
# PHASE 5 - MODUL 19.6
# RAG ENDPOINT
# ==========================================

app = FastAPI(
    title="Local RAG API",
    version="1.0.0"
)

collections = {}


# ==========================================
# REQUEST MODELS
# ==========================================

class RAGRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1
    )

    collection_name: str = "default"

    k: int = Field(
        default=5,
        ge=1,
        le=20
    )

    model: str = "local-tfidf"

    metadata_filter: Optional[dict] = None


class IndexRequest(BaseModel):
    collection_name: str = "default"

    documents: list[dict]


# ==========================================
# INDEX DOCUMENTS
# ==========================================

@app.post("/rag/index")
async def index_documents(
    request: IndexRequest
):

    documents = request.documents

    if not documents:
        raise HTTPException(
            status_code=400,
            detail="No documents provided."
        )

    texts = [
        document["text"]
        for document in documents
        if document.get("text")
    ]

    metadata = [
        document.get("metadata", {})
        for document in documents
        if document.get("text")
    ]

    if not texts:
        raise HTTPException(
            status_code=400,
            detail="Documents contain no valid text."
        )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2)
    )

    vectors = vectorizer.fit_transform(texts)

    collections[request.collection_name] = {
        "documents": texts,
        "metadata": metadata,
        "vectorizer": vectorizer,
        "vectors": vectors
    }

    return {
        "indexed": len(texts),
        "collection": request.collection_name,
        "total": len(texts)
    }


# ==========================================
# RAG QUERY ENDPOINT
# ==========================================

@app.post("/rag/query")
async def rag_query(
    request: RAGRequest
):

    start = time.perf_counter()

    collection = collections.get(
        request.collection_name
    )

    if collection is None:
        raise HTTPException(
            status_code=404,
            detail="Collection not found."
        )

    vectorizer = collection["vectorizer"]

    document_vectors = collection["vectors"]

    query_vector = vectorizer.transform(
        [request.query]
    )

    scores = cosine_similarity(
        query_vector,
        document_vectors
    )[0]

    ranked_indices = scores.argsort()[::-1]

    results = []

    for index in ranked_indices:

        metadata = collection["metadata"][index]

        if request.metadata_filter:
            matched = all(
                metadata.get(key) == value
                for key, value in request.metadata_filter.items()
            )

            if not matched:
                continue

        if scores[index] <= 0:
            continue

        results.append({
            "text": collection["documents"][index],
            "score": round(float(scores[index]), 4),
            **metadata
        })

        if len(results) >= request.k:
            break

    if not results:
        answer = "No relevant documents found."
    else:
        answer = (
            "Relevant information from local documents:\n\n"
            + "\n\n".join(
                item["text"] for item in results
            )
        )

    return {
        "answer": answer,
        "sources": [
            {
                "text": item["text"][:100],
                "score": item["score"],
                "metadata": {
                    key: value
                    for key, value in item.items()
                    if key not in ["text", "score"]
                }
            }
            for item in results
        ],
        "chunks_used": len(results),
        "latency_ms": round(
            (time.perf_counter() - start) * 1000,
            2
        )
    }


# ==========================================
# LIST COLLECTIONS
# ==========================================

@app.get("/rag/collections")
async def list_collections():

    return {
        "collections": list(collections.keys())
    }


# ==========================================
# ROOT
# ==========================================

@app.get("/")
async def root():

    return {
        "module": "19.6",
        "status": "running",
        "message": "Local RAG API"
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
