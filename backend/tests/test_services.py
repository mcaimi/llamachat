from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from app.deps import user_key
from app.services.conversations import ConversationNotFound, ConversationStore, title_from
from app.services.events import (
    events_from_stream_event,
    exception_message,
    normalize_item,
)
from app.services.jobs import JobRegistry


def test_user_key_is_safe_and_distinct():
    assert user_key("a.b") != user_key("a_b")
    for raw in ["../../etc", "user@example.com", "  ", "ünï"]:
        key = user_key(raw)
        assert "/" not in key and ".." not in key.split("-")[0][:2]


def test_store_rejects_bad_ids(tmp_path):
    store = ConversationStore(tmp_path)
    with pytest.raises(ConversationNotFound):
        store.get(user_key("u"), "../x")
    with pytest.raises(ValueError):
        store.list("../evil")


def test_store_roundtrip(tmp_path):
    store = ConversationStore(tmp_path)
    key = user_key("u")
    conv = store.create(key, title="T")
    assert store.get(key, conv.id).title == "T"
    assert [s.id for s in store.list(key)] == [conv.id]
    assert not list((tmp_path / "users" / key).glob(".tmp_*"))


def test_title_from():
    assert title_from("  hello   world ") == "hello world"
    assert title_from("") == "New chat"
    assert len(title_from("x" * 200)) == 60


def test_normalize_items():
    listing = normalize_item(
        NS(
            type="mcp_list_tools",
            id="l1",
            server_label="S",
            tools=[NS(name="t", description="\n d \n", input_schema={"properties": {"a": {"type": "integer"}}})],
        )
    )
    assert listing["tools"][0] == {
        "name": "t",
        "description": "d",
        "parameters": [{"name": "a", "type": "integer", "description": None, "required": False}],
    }
    reasoning = normalize_item(NS(type="reasoning", id="r", summary=[NS(text="a")], content=[NS(text="b")]))
    assert reasoning["text"] == "a\n\nb"
    search = normalize_item(NS(type="file_search_call", id="f", status="completed", queries=["q"], results=None))
    assert search["results"] == [] and search["queries"] == ["q"]
    other = normalize_item(NS(type="mystery", id="z"))
    assert other["kind"] == "mystery"


def test_failed_stream_event_reports_error():
    resp = NS(id="r", model="m", status="failed", error=NS(message="bad"), usage=None)
    events = events_from_stream_event(NS(type="response.failed", response=resp))
    assert events[0] == {"type": "error", "message": "bad"}
    assert events[1]["type"] == "usage"


def test_exception_message_extracts_body():
    exc = Exception("raw")
    exc.status = 500
    exc.body = '{"error": {"message": "Error code: 503"}}'
    assert exception_message(exc) == "Backend error (500): Error code: 503"
    assert exception_message(RuntimeError("plain")) == "plain"


def test_job_follow_replays_and_finishes():
    async def scenario():
        registry = JobRegistry()

        async def work(job):
            await job.emit("a", "one")
            await asyncio.sleep(0.01)
            await job.emit("b", "two")
            return {"ok": True}

        job = registry.start("owner", ["f"], work)
        seen = [item async for item in job.follow()]
        assert [e.message for e in seen[:-1]] == ["one", "two"]
        assert seen[-1].status == "succeeded"
        # late subscribers still get the full history
        late = [item async for item in job.follow(after=0)]
        assert [e.message for e in late[:-1]] == ["two"]
        assert registry.get("someone-else", job.id) is None

        async def failing(job):
            raise RuntimeError("nope")

        bad = registry.start("owner", [], failing)
        final = [item async for item in bad.follow()][-1]
        assert final.status == "failed" and final.error == "nope"

    asyncio.run(scenario())
