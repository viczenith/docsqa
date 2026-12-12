"""FastAPI app: a small web page plus a JSON API.

Run:  uvicorn app.main:app --reload
"""
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.rag import answer_question, get_store

import logging

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="DocsQA", version="1.0.0")


@app.on_event("startup")
def warm_up() -> None:
    """Load the embedding model and vector store once, before the first question."""
    count = get_store()._collection.count()
    log.info("DocsQA ready: %d chunks indexed", count)
STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    count = get_store()._collection.count()
    return {"status": "ok", "chunks": count}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    try:
        result = answer_question(req.question.strip())
    except Exception as exc:  # surface model/API errors clearly
        raise HTTPException(status_code=502, detail=f"Answering failed: {exc}") from exc
    return asdict(result)
