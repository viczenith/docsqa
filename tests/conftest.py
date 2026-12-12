import os
import re
import shutil
import tempfile
from pathlib import Path

import pytest

# Tests run offline: hash embeddings, temporary folders, no LLM calls
_TMP = Path(tempfile.mkdtemp(prefix="docsqa-tests-"))
shutil.copytree(Path(__file__).parent.parent / "data" / "docs", _TMP / "docs")
os.environ["EMBEDDINGS"] = "hash"
os.environ["MIN_RELEVANCE"] = "0.2"
os.environ["DOCS_DIR"] = str(_TMP / "docs")
os.environ["DB_DIR"] = str(_TMP / "chroma")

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
