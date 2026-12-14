"""Vector store helpers on top of the async OGX client."""

from __future__ import annotations

from typing import Any


async def list_vector_stores(client) -> list[Any]:
    return list(await client.vector_stores.list() or [])


async def create_vector_store(
    client, name: str, embedding_model: str, embedding_dimension: int, provider_id: str
) -> Any:
    return await client.vector_stores.create(
        name=name,
        metadata={
            "embedding_model": embedding_model,
            "embedding_dimension": embedding_dimension,
        },
        extra_body={
            "embedding_model": embedding_model,
            "embedding_dimension": embedding_dimension,
            "provider_id": provider_id,
        },
    )


def store_embedding_config(store: Any) -> tuple[str | None, int | None]:
    metadata = getattr(store, "metadata", None) or {}
    model = metadata.get("embedding_model")
    dim = metadata.get("embedding_dimension")
    return model, int(dim) if dim is not None else None


async def model_embedding_dimension(client, model_id: str) -> int | None:
    for m in await client.models.list() or []:
        if m.id == model_id:
            dim = (m.custom_metadata or {}).get("embedding_dimension")
            return int(dim) if dim is not None else None
    return None


async def embed_and_insert(
    client,
    vector_store_id: str,
    chunks: list[dict[str, Any]],
    embedding_model: str,
    embedding_dimension: int | None,
    batch_size: int,
    timeout: float | None = None,
    on_progress=None,
) -> int:
    """Embed chunks in batches and insert them into the vector store."""
    done = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        kwargs: dict[str, Any] = {
            "input": [c["content"] for c in batch],
            "model": embedding_model,
        }
        if embedding_dimension:
            kwargs["dimensions"] = embedding_dimension
        result = await client.embeddings.create(_request_timeout=timeout, **kwargs)
        vectors = sorted(result.data, key=lambda d: d.index)
        if len(vectors) != len(batch):
            raise RuntimeError(
                f"Embedding service returned {len(vectors)} vectors for {len(batch)} chunks"
            )
        payload = []
        for c, v in zip(batch, vectors):
            payload.append(
                {
                    **c,
                    "embedding": v.embedding,
                    "embedding_model": embedding_model,
                    "embedding_dimension": embedding_dimension or len(v.embedding),
                }
            )
        await client.vector_io.insert(
            vector_store_id=vector_store_id, chunks=payload, _request_timeout=timeout
        )
        done += len(batch)
        if on_progress:
            await on_progress(done, len(chunks))
    return done
