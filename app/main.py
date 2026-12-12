"""FastAPI app: a web page plus a JSON API.

Run:  uvicorn app.main:app
"""
import logging
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.ingest import SUPPORTED, IngestError, index_file, list_sources, remove_source
from app.rag import answer_question, get_store

log = logging.getLogger("uvicorn.error")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
_write_lock = threading.Lock()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the embedding model and vector store once, before the first request
    count = get_store()._collection.count()
    log.info("DocsQA ready: %d chunks indexed", count)
    yield


app = FastAPI(title="DocsQA", version="1.1.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def safe_filename(name: str) -> str:
    """Keep only the base name and characters that are safe on every OS."""
    base = Path(name or "").name.strip()
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base)
    if not base or base.startswith("."):
        raise HTTPException(status_code=400, detail="That file name isn't allowed.")
    return base[:120]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": get_store()._collection.count()}


@app.get("/documents")
def documents() -> list[dict]:
    return list_sources(get_store())


@app.post("/documents", status_code=201)
async def upload(file: UploadFile) -> dict:
    name = safe_filename(file.filename)
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(status_code=415, detail="Upload a PDF, Markdown (.md) or text (.txt) file.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Files can be up to 10 MB.")
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty.")

    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    path = settings.docs_dir / name
    with _write_lock:
        previous = path.read_bytes() if path.exists() else None
        path.write_bytes(data)
        try:
            chunks = index_file(get_store(), path)
        except IngestError as exc:
            # Put back the old version (if any) so the folder matches the index
            if previous is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(previous)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    log.info("indexed %s as %d chunks", name, chunks)
    return {"name": name, "chunks": chunks}


@app.delete("/documents/{name}")
def delete(name: str) -> dict:
    name = safe_filename(name)
    with _write_lock:
        removed = remove_source(get_store(), name)
        path = settings.docs_dir / name
        existed = path.exists()
        path.unlink(missing_ok=True)
    if not removed and not existed:
        raise HTTPException(status_code=404, detail="No document with that name.")
    return {"name": name, "removed_chunks": removed}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    if get_store()._collection.count() == 0:
        raise HTTPException(status_code=409, detail="Add a document first, then ask about it.")
    try:
        result = answer_question(req.question.strip())
    except Exception as exc:  # surface model/API errors clearly
        log.exception("answering failed")
        raise HTTPException(status_code=502, detail=f"Answering failed: {exc}") from exc
    return asdict(result)
