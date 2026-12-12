"""Load documents, split them into chunks and store them in Chroma.

Run:  python -m app.ingest   (re-indexes everything in DOCS_DIR)
The web app also indexes single files as they are uploaded.
"""
from collections import Counter
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.embeddings import get_embeddings

SUPPORTED = {".md", ".txt", ".pdf"}


class IngestError(ValueError):
    """A file that can't be indexed, with a message safe to show the user."""


def load_file(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise IngestError(f"{path.name}: only PDF, Markdown and text files are supported")
    docs: list[Document] = []
    if suffix == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            pages = PdfReader(str(path)).pages
        except PdfReadError as exc:
            raise IngestError(f"{path.name}: this PDF couldn't be read") from exc
        for i, page in enumerate(pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                docs.append(Document(text, metadata={"source": path.name, "page": i}))
        if not docs:
            raise IngestError(f"{path.name}: no text found (scanned PDFs need OCR first)")
    else:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise IngestError(f"{path.name}: the file isn't UTF-8 text") from exc
        if not text.strip():
            raise IngestError(f"{path.name}: the file is empty")
        docs.append(Document(text, metadata={"source": path.name, "page": 1}))
    return docs


def load_documents(docs_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            docs.extend(load_file(path))
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(docs)
    seen: Counter[str] = Counter()
    for chunk in chunks:
        source = chunk.metadata["source"]
        chunk.metadata["chunk_id"] = f"{source}#{seen[source]}"
        seen[source] += 1
    return chunks


def open_store(db_dir: Path | None = None) -> Chroma:
    return Chroma(
        collection_name=settings.collection,
        embedding_function=get_embeddings(),
        persist_directory=str(db_dir or settings.db_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


def remove_source(store: Chroma, source: str) -> int:
    ids = store.get(where={"source": source})["ids"]
    if ids:
        store.delete(ids=ids)
    return len(ids)


def index_file(store: Chroma, path: Path) -> int:
    """Index one file, replacing any earlier version with the same name."""
    chunks = split_documents(load_file(path))
    remove_source(store, path.name)
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return len(chunks)


def list_sources(store: Chroma) -> list[dict]:
    metas = store.get(include=["metadatas"])["metadatas"]
    counts = Counter(m["source"] for m in metas)
    return [{"name": name, "chunks": n} for name, n in sorted(counts.items())]


def build_store(chunks: list[Document], db_dir: Path | None = None) -> Chroma:
    store = open_store(db_dir)
    # Re-ingesting replaces old chunks instead of duplicating them
    existing = store.get()["ids"]
    if existing:
        store.delete(ids=existing)
    if chunks:
        store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return store


def main() -> None:
    docs = load_documents(settings.docs_dir)
    if not docs:
        raise SystemExit(f"No .md, .txt or .pdf files found in {settings.docs_dir}")
    chunks = split_documents(docs)
    build_store(chunks)
    print(f"Ingested {len(docs)} documents as {len(chunks)} chunks into {settings.db_dir}")


if __name__ == "__main__":
    main()
