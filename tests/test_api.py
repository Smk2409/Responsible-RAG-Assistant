import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent


def test_api_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "idx"))
    monkeypatch.setenv("DOCS_DIR", str(ROOT / "data" / "sample_docs"))
    from app.main import app
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "index_ready": True}
        r = client.post("/ask", json={"question": "How long must passwords be?"})
        assert r.status_code == 200 and "14" in r.json()["answer"]
        assert client.post("/ask", json={"question": "hi"}).status_code == 422  # too short
        assert client.get("/metrics").json()["requests"] >= 1
