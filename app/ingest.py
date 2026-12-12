"""Load documents, split them into chunks and store them in Chroma.

Run:  python -m app.ingest
"""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.embeddings import get_embeddings

SUPPORTED = {".md", ".txt", ".pdf"}


def load_documents(docs_dir: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED or not path.is_file():
            continue
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            for i, page in enumerate(PdfReader(str(path)).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(Document(text, metadata={"source": path.name, "page": i}))
        else:
            text = path.read_text(encoding="utf-8")
            docs.append(Document(text, metadata={"source": path.name, "page": 1}))
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{chunk.metadata['source']}#{i}"
    return chunks


def build_store(chunks: list[Document], db_dir: Path | None = None) -> Chroma:
    store = Chroma(
        collection_name=settings.collection,
        embedding_function=get_embeddings(),
        persist_directory=str(db_dir or settings.db_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
    # Re-ingesting replaces old chunks instead of duplicating them
    existing = store.get()["ids"]
    if existing:
        store.delete(ids=existing)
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
