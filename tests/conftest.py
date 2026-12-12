import os
import re

import pytest

# Tests run offline: hash embeddings, a temporary vector store, no LLM calls
os.environ["EMBEDDINGS"] = "hash"
os.environ["MIN_RELEVANCE"] = "0.2"

from langchain_core.runnables import RunnableLambda  # noqa: E402

from app.ingest import build_store, load_documents, split_documents  # noqa: E402
from app.config import settings  # noqa: E402
from app.rag import ModelAnswer  # noqa: E402


class FakeLLM:
    """Stands in for a chat model: answers with the first passage and cites it."""

    def __init__(self, cite=None, answer=None):
        self.cite = cite
        self.answer = answer

    def with_structured_output(self, schema):
        def run(prompt_value):
            text = prompt_value.to_string()
            first = re.search(r"\[1\] \([^)]*\)\n(.+)", text)
            answer = self.answer or (first.group(1) if first else "")
            return ModelAnswer(answer=answer, citations=self.cite if self.cite is not None else [1])

        return RunnableLambda(run)


@pytest.fixture(scope="session")
def store(tmp_path_factory):
    chunks = split_documents(load_documents(settings.docs_dir))
    return build_store(chunks, db_dir=tmp_path_factory.mktemp("chroma"))
