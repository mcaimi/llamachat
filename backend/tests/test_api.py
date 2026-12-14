from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import sse_events

SETTINGS = {"model": "m1"}


def new_conv(client, headers=None) -> str:
    r = client.post("/api/conversations", json={}, headers=headers or {})
    assert r.status_code == 201
    return r.json()["id"]


def turn(client, conv_id, message="Hi", headers=None, files=None, **settings):
    return client.post(
        f"/api/conversations/{conv_id}/turns",
        data={"message": message, "settings": json.dumps({**SETTINGS, **settings})},
        files=files,
        headers=headers or {},
    )


# --- meta / catalog ------------------------------------------------------------


def test_config_and_me(client):
    cfg = client.get("/api/config").json()
    assert cfg["defaults"]["model"] == "m1"
    assert "png" in cfg["supported_img_formats"]
    assert client.get("/api/me").json() == {"id": "local"}
    assert client.get("/api/me", headers={"X-Forwarded-User": "alice"}).json() == {"id": "alice"}


def test_require_user(settings, fake_client):
    settings.auth.require_user = True
    with TestClient(create_app(settings=settings, client=fake_client)) as c:
        assert c.get("/api/me").status_code == 401
        assert c.get("/api/me", headers={"X-Forwarded-User": "bob"}).status_code == 200
        # health stays reachable for probes
        assert c.get("/api/health").json()["status"] == "ok"


def test_catalog(client):
    assert [m["id"] for m in client.get("/api/models?type=llm").json()] == ["m1"]
    emb = client.get("/api/models?type=embedding").json()
    assert emb[0]["embedding_dimension"] == 4
    assert client.get("/api/providers?api=vector_io").json() == [
        {"provider_id": "faiss", "api": "vector_io"}
    ]
    connectors = client.get("/api/connectors").json()
    assert [c["connector_id"] for c in connectors] == ["mcp::demo"]
    tools = client.get("/api/connectors/mcp::demo/tools").json()
    assert tools[0]["description"] == "Look up things"
    assert tools[0]["parameters"] == [
        {"name": "q", "type": "string", "description": None, "required": True}
    ]


def test_create_vector_store(client, fake_client):
    body = {"name": "docs", "embedding_model": "emb", "provider_id": "faiss"}
    r = client.post("/api/vector-stores", json=body)
    assert r.status_code == 201
    assert r.json()["embedding_dimension"] == 4  # taken from the model metadata
    assert client.post("/api/vector-stores", json=body).status_code == 409


# --- conversations ---------------------------------------------------------------


def test_conversation_crud_and_isolation(client):
    cid = new_conv(client)
    assert [c["id"] for c in client.get("/api/conversations").json()] == [cid]

    alice = {"X-Forwarded-User": "alice"}
    assert client.get(f"/api/conversations/{cid}", headers=alice).status_code == 404
    assert client.get("/api/conversations", headers=alice).json() == []
    assert client.delete(f"/api/conversations/{cid}", headers=alice).status_code == 404

    r = client.patch(f"/api/conversations/{cid}", json={"title": "Renamed"})
    assert r.json()["title"] == "Renamed"
    assert client.delete(f"/api/conversations/{cid}").status_code == 204
    assert client.get(f"/api/conversations/{cid}").status_code == 404


def test_invalid_conversation_ids(client):
    for bad in ["..%2F..%2Fetc", "abc", "0" * 31 + "g"]:
        assert client.get(f"/api/conversations/{bad}").status_code == 404


def test_import_legacy_and_export(client):
    legacy = json.dumps([{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!"}])
    r = client.post("/api/conversations/import", files={"file": ("old.json", legacy, "application/json")})
    assert r.status_code == 201
    conv = r.json()
    assert conv["title"] == "Hello"
    assert len(conv["messages"]) == 2

    md = client.get(f"/api/conversations/{conv['id']}/export.md")
    assert "### User" in md.text and "Hi!" in md.text
    exported = client.get(f"/api/conversations/{conv['id']}/export.json").json()
    assert exported["id"] == conv["id"]

    bad = client.post("/api/conversations/import", files={"file": ("x.json", "{}", "application/json")})
    assert bad.status_code == 422


# --- turns -------------------------------------------------------------------------


def test_streaming_turn_persists_and_continues(client, fake_client):
    cid = new_conv(client)
    events = sse_events(turn(client, cid, "Hello there", mode="agent", mcp_connectors=["mcp::demo"]).text)
    types = [e["type"] for e in events]
    assert types == ["text.delta", "item", "text.delta", "usage", "done"]
    assert events[1]["item"]["kind"] == "mcp_call"
    assert events[1]["item"]["arguments"] == {"q": "x"}
    assert events[-1]["message"]["content"] == "Hello world"

    first = fake_client.responses.calls[0]
    assert first["tools"] == [{"type": "mcp", "connector_id": "mcp::demo", "server_label": "Demo"}]
    assert first["previous_response_id"] is None
    assert first["input"][-1]["content"][0] == {"type": "input_text", "text": "Hello there"}

    conv = client.get(f"/api/conversations/{cid}").json()
    assert conv["title"] == "Hello there"
    assert conv["last_response_id"] == "resp_1"
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]
    assert conv["messages"][1]["items"][0]["name"] == "lookup"

    sse_events(turn(client, cid, "Again", stream=False).text)
    second = fake_client.responses.calls[1]
    assert second["previous_response_id"] == "resp_1"
    assert len(second["input"]) == 1  # no replay when the thread exists
    assert "tools" not in second  # chat mode


def test_failed_turn_keeps_thread(client, fake_client):
    cid = new_conv(client)
    turn(client, cid, stream=False)
    fake_client.responses.next = RuntimeError("boom")
    events = sse_events(turn(client, cid, stream=False).text)
    assert events[0] == {"type": "error", "message": "boom"}
    assert events[-1]["message"]["error"] == "boom"
    conv = client.get(f"/api/conversations/{cid}").json()
    assert conv["last_response_id"] == "resp_1"


def test_imported_history_is_replayed(client, fake_client):
    legacy = json.dumps([{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}])
    cid = client.post("/api/conversations/import", files={"file": ("h.json", legacy)}).json()["id"]
    turn(client, cid, "C", stream=False)
    sent = fake_client.responses.calls[0]["input"]
    assert sent[:2] == [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}]
    assert sent[2]["role"] == "user"


def test_image_attachment(client, fake_client):
    cid = new_conv(client)
    files = [("files", ("pic.png", b"\x89PNG", "image/png"))]
    events = sse_events(turn(client, cid, "What is it?", files=files, stream=False).text)
    assert events[-1]["type"] == "done"
    content = fake_client.responses.calls[0]["input"][-1]["content"]
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"].startswith("data:image/png;base64,")
    conv = client.get(f"/api/conversations/{cid}").json()
    assert conv["messages"][0]["attachments"] == [{"name": "pic.png", "kind": "image"}]


def test_document_attachment(client, fake_client, monkeypatch):
    from app.services import documents

    monkeypatch.setattr(documents, "to_markdown", lambda doc: f"# {doc.name}")
    cid = new_conv(client)
    files = [("files", ("notes.md", b"hello", "text/markdown"))]
    events = sse_events(turn(client, cid, "Summarize", files=files, stream=False).text)
    assert events[0]["type"] == "status"
    text = fake_client.responses.calls[0]["input"][-1]["content"][0]["text"]
    assert '<document name="notes.md">' in text and "# notes.md" in text


def test_turn_validation(client):
    cid = new_conv(client)
    assert turn(client, cid, "   ").status_code == 422
    files = [("files", ("run.sh", b"x", "text/plain"))]
    assert turn(client, cid, "x", files=files).status_code == 415
    r = client.post(f"/api/conversations/{cid}/turns", data={"message": "x", "settings": "{"})
    assert r.status_code == 422
    assert turn(client, "f" * 32, "x").status_code == 404


def test_unknown_connector_reports_error(client):
    cid = new_conv(client)
    events = sse_events(turn(client, cid, mode="agent", mcp_connectors=["mcp::nope"]).text)
    assert events[0]["type"] == "error"
    assert "mcp::nope" in events[0]["message"]


# --- ingestion ---------------------------------------------------------------------


def test_ingestion_job(client, fake_client, monkeypatch):
    from app.services import documents

    monkeypatch.setattr(documents, "get_converter", lambda *a: object())
    monkeypatch.setattr(documents, "convert", lambda doc, conv: doc.name)
    monkeypatch.setattr(
        documents,
        "chunk",
        lambda name: [
            {"chunk_id": f"{name}_{i}", "content": f"c{i}", "metadata": {}, "chunk_metadata": {}}
            for i in range(3)
        ],
    )
    options = {"embedding_model": "emb", "provider_id": "faiss", "new_collection_name": "kb"}
    r = client.post(
        "/api/ingest",
        data={"options": json.dumps(options)},
        files=[("files", ("a.pdf", b"%PDF", "application/pdf"))],
    )
    assert r.status_code == 202
    job_id = r.json()["id"]

    events = sse_events(client.get(f"/api/ingest/{job_id}/events").text)
    assert events[-1]["type"] == "done"
    job = events[-1]["job"]
    assert job["status"] == "succeeded", job
    assert job["result"]["chunks"] == 3
    inserted = fake_client.inserted[0]
    assert inserted["vector_store_id"] == "vs_0"
    assert inserted["chunks"][0]["embedding_dimension"] == 4

    # jobs are private to their owner
    assert client.get(f"/api/ingest/{job_id}", headers={"X-Forwarded-User": "eve"}).status_code == 404


def test_ingestion_validation(client):
    files = [("files", ("a.pdf", b"%PDF", "application/pdf"))]
    no_target = {"embedding_model": "emb", "provider_id": "faiss"}
    assert client.post("/api/ingest", data={"options": json.dumps(no_target)}, files=files).status_code == 422
    opts = {**no_target, "new_collection_name": "kb"}
    bad = [("files", ("a.exe", b"x", "application/octet-stream"))]
    assert client.post("/api/ingest", data={"options": json.dumps(opts)}, files=bad).status_code == 415
