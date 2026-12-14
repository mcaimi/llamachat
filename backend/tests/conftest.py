from __future__ import annotations

import json
from types import SimpleNamespace as NS
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


class FakeStream:
    def __init__(self, events: list[Any]) -> None:
        self.events = events
        self.closed = False

    def __aiter__(self):
        async def gen():
            for e in self.events:
                yield e

        return gen()

    async def close(self) -> None:
        self.closed = True


def completed_response(text: str, rid: str = "resp_1", items: list[Any] | None = None):
    return NS(
        id=rid,
        model="m1",
        status="completed",
        error=None,
        usage=NS(input_tokens=3, output_tokens=4, total_tokens=7),
        output=[
            *(items or []),
            NS(type="message", content=[NS(type="output_text", text=text)]),
        ],
    )


def mcp_call_item():
    return NS(
        type="mcp_call",
        id="call_1",
        name="lookup",
        server_label="Demo",
        arguments='{"q": "x"}',
        output='{"ok": true}',
        error=None,
    )


class FakeResponses:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.next: Any = None

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.next, Exception):
            raise self.next
        if kwargs.get("stream"):
            resp = completed_response("Hello world", rid=f"resp_{len(self.calls)}", items=[mcp_call_item()])
            return FakeStream(
                [
                    NS(type="response.created", response=NS(id=resp.id)),
                    NS(type="response.output_text.delta", delta="Hello "),
                    NS(type="response.output_item.done", item=mcp_call_item()),
                    NS(type="response.output_text.delta", delta="world"),
                    NS(type="response.completed", response=resp),
                ]
            )
        return completed_response("Plain answer", rid=f"resp_{len(self.calls)}")


class FakeClient:
    def __init__(self) -> None:
        self.responses = FakeResponses()
        self.inserted: list[dict[str, Any]] = []
        self.stores: list[Any] = []

        async def models_list():
            return [
                NS(id="m1", custom_metadata={"model_type": "llm", "provider_id": "p"}),
                NS(
                    id="emb",
                    custom_metadata={"model_type": "embedding", "embedding_dimension": 4},
                ),
            ]

        async def providers_list():
            return [NS(provider_id="faiss", api="vector_io"), NS(provider_id="x", api="inference")]

        async def connectors_get():
            return [
                NS(connector_id="mcp::demo", server_label="Demo", server_description=None),
                NS(connector_id="other::x", server_label="X", server_description=None),
            ]

        async def connector_tools(connector_id):
            return [
                NS(
                    name="lookup",
                    description=" Look up things ",
                    input_schema={"properties": {"q": {"type": "string"}}, "required": ["q"]},
                )
            ]

        async def stores_list():
            return list(self.stores)

        async def stores_create(name, metadata, extra_body):
            store = NS(id=f"vs_{len(self.stores)}", name=name, metadata=metadata, file_counts=None, created_at=1)
            self.stores.append(store)
            return store

        async def embeddings_create(input, model, dimensions=None, _request_timeout=None):
            return NS(data=[NS(index=i, embedding=[0.1] * 4) for i, _ in enumerate(input)])

        async def vector_io_insert(vector_store_id, chunks, _request_timeout=None):
            self.inserted.append({"vector_store_id": vector_store_id, "chunks": chunks})

        self.models = NS(list=models_list)
        self.providers = NS(list=providers_list)
        self.connectors = NS(
            connectors_v1alpha_admin_connectors_get=connectors_get,
            connector_tools_v1alpha_admin_connectors_connector_id_tools_get=connector_tools,
        )
        self.vector_stores = NS(list=stores_list, create=stores_create)
        self.embeddings = NS(create=embeddings_create)
        self.vector_io = NS(insert=vector_io_insert)


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        openai={"history_dir": str(tmp_path / "histories"), "model": "m1"},
        server={"static_dir": str(tmp_path / "nostatic")},
    )


@pytest.fixture
def client(settings, fake_client):
    app = create_app(settings=settings, client=fake_client)
    with TestClient(app) as c:
        yield c


def sse_events(text: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[len("data: "):])
        for line in text.splitlines()
        if line.startswith("data: ")
    ]
