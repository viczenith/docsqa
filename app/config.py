"""Settings, read from environment variables (or a .env file)."""
import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass


@dataclass(frozen=True)
class Settings:
    # Where documents live and where the vector store is saved
    docs_dir: Path = Path(os.getenv("DOCS_DIR", "data/docs"))
    db_dir: Path = Path(os.getenv("DB_DIR", ".chroma"))
    collection: str = os.getenv("COLLECTION", "docs")

    # Embeddings: "huggingface" (local, free) or "hash" (no download, for tests/offline)
    embeddings: str = os.getenv("EMBEDDINGS", "huggingface")
    hf_model: str = os.getenv("HF_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Any OpenAI-compatible chat API (OpenAI, Groq, Together, a local Ollama server...)
    llm_base_url: str | None = os.getenv("LLM_BASE_URL") or None
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # Retrieval
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "400"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "60"))
    top_k: int = int(os.getenv("TOP_K", "3"))
    # Below this relevance score we refuse instead of guessing
    min_relevance: float = float(os.getenv("MIN_RELEVANCE", "0.25"))


settings = Settings()
