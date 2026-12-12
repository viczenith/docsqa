from app.config import settings
from app.ingest import load_documents, split_documents
from app.rag import NOT_FOUND, answer_question, retrieve
from evals.run_eval import evaluate
from tests.conftest import FakeLLM


def test_chunks_keep_source_and_unique_ids():
    chunks = split_documents(load_documents(settings.docs_dir))
    assert chunks, "sample documents should produce chunks"
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.metadata["source"].endswith(".md") for c in chunks)


def test_retrieval_finds_the_right_document(store):
    top = retrieve(store, "minimum password length characters")
    assert top[0][0].metadata["source"] == "it-security.md"


def test_answer_cites_retrieved_source(store):
    result = answer_question("How many days of annual leave do staff get?", store=store, llm=FakeLLM())
    assert not result.refused
    assert result.sources and result.sources[0].source == "hr-handbook.md"


def test_refuses_when_nothing_is_relevant(store):
    result = answer_question("quantum chromodynamics lattice gauge", store=store, llm=FakeLLM())
    assert result.refused and result.answer == NOT_FOUND


def test_refuses_when_model_cites_nothing(store):
    result = answer_question("How long is paternity leave?", store=store, llm=FakeLLM(cite=[]))
    assert result.refused


def test_invalid_citations_are_dropped(store):
    result = answer_question("How long is paternity leave?", store=store, llm=FakeLLM(cite=[1, 99]))
    assert [s.number for s in result.sources] == [1]


def test_retrieval_eval_runs(store):
    report = evaluate(retrieval_only=True, store=store)
    assert report["summary"]["retrieval_hit_rate"] >= 0.8
