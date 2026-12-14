"""Document ingestion pipeline: convert -> chunk -> (create store) -> embed -> insert."""

from __future__ import annotations

import asyncio
from typing import Any

from app.config import Settings
from app.schemas import IngestOptions
from app.services import documents, vectorio
from app.services.jobs import Job


async def run_ingestion(
    job: Job,
    client,
    settings: Settings,
    options: IngestOptions,
    uploads: list[documents.UploadedDocument],
) -> dict[str, Any]:
    total = len(uploads)
    timeout = float(settings.vectorstore.embedding_timeout)

    # Resolve or create the target vector store first, so a bad selection
    # fails fast instead of after a long conversion.
    stores = await vectorio.list_vector_stores(client)
    if options.vector_store_id:
        store = next((s for s in stores if s.id == options.vector_store_id), None)
        if store is None:
            raise ValueError(f"Vector store '{options.vector_store_id}' not found")
        embedding_model, embedding_dimension = vectorio.store_embedding_config(store)
        if not embedding_model:
            raise ValueError(
                f"Vector store '{store.name}' has no embedding_model in its metadata. "
                "Re-create the collection to fix this."
            )
        if embedding_model != options.embedding_model:
            await job.emit(
                "prepare",
                f"Using the collection's embedding model '{embedding_model}'",
            )
    else:
        name = (options.new_collection_name or "").strip()
        if not name:
            raise ValueError("A collection name is required to create a new collection")
        if any(s.name == name for s in stores):
            raise ValueError(f"A collection named '{name}' already exists")
        embedding_model = options.embedding_model
        embedding_dimension = (
            await vectorio.model_embedding_dimension(client, embedding_model)
            or settings.vectorstore.embedding_dimensions
        )
        store = None

    # Convert
    await job.emit("convert", "Loading document converter…", progress=0.0)
    converter = await asyncio.to_thread(
        documents.get_converter, options.do_ocr, options.do_table_structure, options.pdf_backend
    )
    converted = []
    for i, upload in enumerate(uploads):
        await job.emit("convert", f"Converting {upload.name} ({i + 1}/{total})", progress=i / total)
        converted.append(await asyncio.to_thread(documents.convert, upload, converter))
    await job.emit("convert", f"Converted {total} document(s)", progress=1.0)

    # Chunk
    chunks: list[dict[str, Any]] = []
    for i, result in enumerate(converted):
        await job.emit("chunk", f"Chunking {uploads[i].name}", progress=i / total)
        chunks.extend(await asyncio.to_thread(documents.chunk, result))
    await job.emit("chunk", f"Produced {len(chunks)} chunk(s)", progress=1.0)
    if not chunks:
        raise ValueError("No content could be extracted from the uploaded documents")

    # Create store if needed
    if store is None:
        await job.emit("store", f"Creating collection '{options.new_collection_name}'")
        store = await vectorio.create_vector_store(
            client,
            name=options.new_collection_name.strip(),
            embedding_model=embedding_model,
            embedding_dimension=embedding_dimension,
            provider_id=options.provider_id,
        )

    # Embed + insert
    async def progress(done: int, count: int) -> None:
        await job.emit("embed", f"Embedded {done}/{count} chunks", progress=done / count)

    await job.emit("embed", f"Embedding {len(chunks)} chunks with {embedding_model}", progress=0.0)
    inserted = await vectorio.embed_and_insert(
        client,
        vector_store_id=store.id,
        chunks=chunks,
        embedding_model=embedding_model,
        embedding_dimension=embedding_dimension,
        batch_size=settings.vectorstore.embedding_batch_size,
        timeout=timeout,
        on_progress=progress,
    )
    await job.emit("done", f"Inserted {inserted} chunks into '{store.name}'", progress=1.0)
    return {
        "vector_store_id": store.id,
        "vector_store_name": store.name,
        "documents": total,
        "chunks": inserted,
    }
