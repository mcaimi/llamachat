"""Read-mostly catalog of backend resources: models, providers, MCP connectors,
tools and vector stores."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, status

from app.deps import ClientDep, SettingsDep, UserDep
from app.schemas import (
    ConnectorInfo,
    ModelInfo,
    ProviderInfo,
    ToolInfo,
    VectorStoreCreate,
    VectorStoreInfo,
)
from app.services import vectorio
from app.services.events import dump, tool_parameters

router = APIRouter(tags=["catalog"])


def _store_info(store) -> VectorStoreInfo:
    model, dim = vectorio.store_embedding_config(store)
    counts = getattr(store, "file_counts", None)
    return VectorStoreInfo(
        id=store.id,
        name=getattr(store, "name", None),
        embedding_model=model,
        embedding_dimension=dim,
        file_counts=dump(counts) if counts is not None else None,
        created_at=getattr(store, "created_at", None),
    )


@router.get("/models", response_model=list[ModelInfo])
async def list_models(
    client: ClientDep,
    _: UserDep,
    type: Literal["llm", "embedding", "rerank"] | None = Query(default=None),
):
    out = []
    for m in await client.models.list() or []:
        meta = m.custom_metadata or {}
        model_type = meta.get("model_type")
        if type and model_type != type:
            continue
        dim = meta.get("embedding_dimension")
        out.append(
            ModelInfo(
                id=m.id,
                type=model_type,
                provider_id=meta.get("provider_id"),
                embedding_dimension=int(dim) if dim is not None else None,
            )
        )
    return out


@router.get("/providers", response_model=list[ProviderInfo])
async def list_providers(client: ClientDep, _: UserDep, api: str | None = None):
    return [
        ProviderInfo(provider_id=p.provider_id, api=p.api)
        for p in await client.providers.list() or []
        if not api or p.api == api
    ]


@router.get("/connectors", response_model=list[ConnectorInfo])
async def list_connectors(client: ClientDep, _: UserDep):
    connectors = await client.connectors.connectors_v1alpha_admin_connectors_get()
    return [
        ConnectorInfo(
            connector_id=c.connector_id,
            server_label=c.server_label or c.connector_id,
            description=getattr(c, "server_description", None),
        )
        for c in connectors or []
        if c.connector_id.startswith("mcp::")
    ]


@router.get("/connectors/{connector_id}/tools", response_model=list[ToolInfo])
async def list_connector_tools(connector_id: str, client: ClientDep, _: UserDep):
    tools = await client.connectors.connector_tools_v1alpha_admin_connectors_connector_id_tools_get(
        connector_id=connector_id
    )
    return [
        ToolInfo(
            name=t.name,
            description=(t.description or "").strip() or None,
            parameters=tool_parameters(getattr(t, "input_schema", None)),
        )
        for t in tools or []
    ]


@router.get("/vector-stores", response_model=list[VectorStoreInfo])
async def list_vector_stores(client: ClientDep, _: UserDep):
    return [_store_info(s) for s in await vectorio.list_vector_stores(client)]


@router.post(
    "/vector-stores", response_model=VectorStoreInfo, status_code=status.HTTP_201_CREATED
)
async def create_vector_store(
    body: VectorStoreCreate, client: ClientDep, settings: SettingsDep, _: UserDep
):
    stores = await vectorio.list_vector_stores(client)
    if any(s.name == body.name for s in stores):
        raise HTTPException(status.HTTP_409_CONFLICT, f"Collection '{body.name}' already exists")
    dim = (
        body.embedding_dimension
        or await vectorio.model_embedding_dimension(client, body.embedding_model)
        or settings.vectorstore.embedding_dimensions
    )
    store = await vectorio.create_vector_store(
        client, body.name, body.embedding_model, dim, body.provider_id
    )
    return _store_info(store)
