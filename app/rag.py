"""Retrieval and answer generation.

The pipeline:
1. Retrieve the top-k chunks with relevance scores.
2. If nothing is relevant enough, refuse without calling the model.
3. Ask the model for a structured answer that cites chunk numbers.
4. Drop any citation that doesn't point at a retrieved chunk, and refuse
   if the model answered without citing anything.
"""
import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.config import settings
from app.embeddings import get_embeddings

log = logging.getLogger("uvicorn.error")

NOT_FOUND = "I couldn't find that in the documents."

SYSTEM_PROMPT = """You answer questions using ONLY the numbered context passages.
Rules:
- If the passages don't contain the answer, set answer to "{not_found}" and cite nothing.
- Every factual sentence must be supported by a passage you cite by its number.
- Never invent numbers, names or dates that are not in the passages.
- Keep the answer short and plain."""

USER_PROMPT = """Context passages:
{context}

Question: {question}"""


class ModelAnswer(BaseModel):
    answer: str = Field(description="The answer, or the not-found message")
    citations: list[int] = Field(default_factory=list, description="Numbers of the passages used")


@dataclass
class Source:
    number: int
    source: str
    page: int
    score: float
    snippet: str


@dataclass
class Result:
    answer: str
    sources: list[Source] = field(default_factory=list)
    refused: bool = False


@lru_cache(maxsize=1)
def get_store() -> Chroma:
    return Chroma(
        collection_name=settings.collection,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.db_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


@lru_cache(maxsize=1)
def get_llm() -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        temperature=0,
        timeout=30,
        max_retries=1,
    )


def retrieve(store: Chroma, question: str, k: int | None = None) -> list[tuple[Document, float]]:
    return store.similarity_search_with_relevance_scores(question, k=k or settings.top_k)


def format_context(hits: list[tuple[Document, float]]) -> str:
    return "\n\n".join(
        f"[{i}] ({doc.metadata['source']}, page {doc.metadata.get('page', 1)})\n{doc.page_content}"
        for i, (doc, _) in enumerate(hits, start=1)
    )


def answer_question(
    question: str,
    store: Chroma | None = None,
    llm: BaseChatModel | None = None,
) -> Result:
    store = store or get_store()
    t0 = time.perf_counter()
    hits = [(d, s) for d, s in retrieve(store, question) if s >= settings.min_relevance]
    log.info("retrieved %d relevant chunks in %.2fs", len(hits), time.perf_counter() - t0)
    if not hits:
        return Result(answer=NOT_FOUND, refused=True)

    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("user", USER_PROMPT)])
    chain = prompt | (llm or get_llm()).with_structured_output(ModelAnswer)
    t1 = time.perf_counter()
    out: ModelAnswer = chain.invoke(
        {"not_found": NOT_FOUND, "context": format_context(hits), "question": question}
    )
    log.info("model answered in %.2fs", time.perf_counter() - t1)

    valid = sorted({n for n in out.citations if 1 <= n <= len(hits)})
    if not valid or out.answer.strip() == NOT_FOUND:
        return Result(answer=NOT_FOUND, refused=True)

    sources = [
        Source(
            number=n,
            source=hits[n - 1][0].metadata["source"],
            page=hits[n - 1][0].metadata.get("page", 1),
            score=round(hits[n - 1][1], 3),
            snippet=hits[n - 1][0].page_content[:240],
        )
        for n in valid
    ]
    return Result(answer=out.answer.strip(), sources=sources)
