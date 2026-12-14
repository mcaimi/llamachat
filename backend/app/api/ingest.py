"""Document ingestion jobs."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status
from pydantic import ValidationError

from app.api.sse import sse_response
from app.deps import ClientDep, JobsDep, SettingsDep, UserDep
from app.schemas import IngestOptions, JobEvent, JobInfo
from app.services.chat import extension
from app.services.documents import UploadedDocument
from app.services.ingest import run_ingestion

router = APIRouter(prefix="/ingest", tags=["ingest"])

MAX_UPLOAD_BYTES = 200 * 1024 * 1024


@router.post("", response_model=JobInfo, status_code=status.HTTP_202_ACCEPTED)
async def start_ingestion(
    user: UserDep,
    client: ClientDep,
    settings: SettingsDep,
    jobs: JobsDep,
    options: Annotated[str, Form()],
    files: Annotated[list[UploadFile], File()],
):
    try:
        opts = IngestOptions.model_validate(json.loads(options))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Invalid options: {exc}") from exc
    if not opts.vector_store_id and not (opts.new_collection_name or "").strip():
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Select an existing collection or provide a new collection name",
        )

    allowed = {f.lower() for f in settings.features.supported_data_formats}
    uploads: list[UploadedDocument] = []
    for f in files:
        name = f.filename or "upload"
        if extension(name) not in allowed:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"Unsupported file type: {name}")
        data = await f.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File too large: {name}")
        uploads.append(UploadedDocument(name=name, data=data))
    if not uploads:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "No files uploaded")

    job = jobs.start(
        owner=user.key,
        files=[u.name for u in uploads],
        work=lambda job: run_ingestion(job, client, settings, opts, uploads),
    )
    return job.info()


@router.get("", response_model=list[JobInfo])
async def list_jobs(user: UserDep, jobs: JobsDep):
    return [j.info() for j in jobs.list(user.key)]


@router.get("/{job_id}", response_model=JobInfo)
async def get_job(job_id: str, user: UserDep, jobs: JobsDep):
    job = jobs.get(user.key, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return job.info()


@router.get(
    "/{job_id}/events",
    responses={200: {"content": {"text/event-stream": {}}, "description": "SSE event stream"}},
)
async def job_events(
    job_id: str, user: UserDep, jobs: JobsDep, after: int = Query(default=-1, ge=-1)
):
    """Stream job progress: ``{"type":"progress","event":...}`` then ``{"type":"done","job":...}``."""
    job = jobs.get(user.key, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")

    async def events():
        async for item in job.follow(after=after):
            if isinstance(item, JobEvent):
                yield {"type": "progress", "event": item.model_dump(mode="json")}
            else:
                yield {"type": "done", "job": item.model_dump(mode="json")}

    return sse_response(events())
