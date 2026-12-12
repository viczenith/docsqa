import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.ingest import build_store, load_documents, split_documents


@pytest.fixture(scope="module")
def client():
    build_store(split_documents(load_documents(settings.docs_dir)))
    from app.main import app

    with TestClient(app) as c:
        yield c


def names(client):
    return [d["name"] for d in client.get("/documents").json()]


def test_lists_sample_documents(client):
    assert names(client) == ["hr-handbook.md", "it-security.md"]


def test_upload_index_and_delete(client):
    body = b"# Travel policy\n\nFlights over six hours may be booked in premium economy.\n"
    r = client.post("/documents", files={"file": ("travel.md", body, "text/markdown")})
    assert r.status_code == 201 and r.json()["chunks"] >= 1
    assert "travel.md" in names(client)
    assert (settings.docs_dir / "travel.md").exists()

    # Uploading again replaces the old chunks instead of duplicating them
    r2 = client.post("/documents", files={"file": ("travel.md", body, "text/markdown")})
    count = {d["name"]: d["chunks"] for d in client.get("/documents").json()}["travel.md"]
    assert count == r2.json()["chunks"]

    r = client.delete("/documents/travel.md")
    assert r.status_code == 200
    assert "travel.md" not in names(client)
    assert not (settings.docs_dir / "travel.md").exists()


def test_rejects_unsupported_type(client):
    r = client.post("/documents", files={"file": ("notes.docx", b"abc", "application/octet-stream")})
    assert r.status_code == 415


def test_rejects_empty_and_bad_text(client):
    assert client.post("/documents", files={"file": ("empty.md", b"", "text/markdown")}).status_code == 400
    r = client.post("/documents", files={"file": ("bad.txt", b"\xff\xfe\x00bad", "text/plain")})
    assert r.status_code == 422
    assert "bad.txt" not in names(client)
    assert not (settings.docs_dir / "bad.txt").exists()


def test_path_tricks_are_neutralised(client):
    r = client.post("/documents", files={"file": ("../../evil.md", b"# hi\nhello there", "text/markdown")})
    assert r.status_code == 201 and r.json()["name"] == "evil.md"
    assert (settings.docs_dir / "evil.md").exists()
    client.delete("/documents/evil.md")


def test_delete_unknown_is_404(client):
    assert client.delete("/documents/nope.md").status_code == 404
