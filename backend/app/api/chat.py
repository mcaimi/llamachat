"""Conversations (per user) and chat turns."""

from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import PlainTextResponse
from pydantic import ValidationError

from app.api.sse import sse_response
from app.deps import ClientDep, SettingsDep, StoreDep, UserDep
from app.schemas import (
    Conversation,
    ConversationCreate,
    ConversationSummary,
    ConversationUpdate,
    TurnSettings,
)
from app.services.chat import Upload, extension, run_turn
from app.services.conversations import ConversationNotFound, to_markdown

router = APIRouter(prefix="/conversations", tags=["conversations"])

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def _not_found() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")


@router.get("", response_model=list[ConversationSummary])
async def list_conversations(user: UserDep, store: StoreDep):
    return store.list(user.key)


@router.post("", response_model=Conversation, status_code=status.HTTP_201_CREATED)
async def create_conversation(body: ConversationCreate, user: UserDep, store: StoreDep):
    return store.create(user.key, title=body.title)


@router.post("/import", response_model=Conversation, status_code=status.HTTP_201_CREATED)
async def import_conversation(
    user: UserDep,
    store: StoreDep,
    file: Annotated[UploadFile, File()],
):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File too large")
    try:
        return store.import_document(user.key, raw, title=None)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc


@router.get("/{conv_id}", response_model=Conversation)
async def get_conversation(conv_id: str, user: UserDep, store: StoreDep):
    try:
        return store.get(user.key, conv_id)
    except ConversationNotFound:
        raise _not_found() from None


@router.patch("/{conv_id}", response_model=Conversation)
async def rename_conversation(
    conv_id: str, body: ConversationUpdate, user: UserDep, store: StoreDep
):
    async with store.lock(user.key, conv_id):
        try:
            conv = store.get(user.key, conv_id)
        except ConversationNotFound:
            raise _not_found() from None
        conv.title = body.title.strip()
        return store.save(user.key, conv)


@router.delete("/{conv_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_conversation(conv_id: str, user: UserDep, store: StoreDep):
    if store.lock(user.key, conv_id).locked():
        raise HTTPException(status.HTTP_409_CONFLICT, "A reply is still being generated")
    try:
        store.delete(user.key, conv_id)
    except ConversationNotFound:
        raise _not_found() from None
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{conv_id}/export.md", response_class=PlainTextResponse)
async def export_markdown(conv_id: str, user: UserDep, store: StoreDep):
    try:
        conv = store.get(user.key, conv_id)
    except ConversationNotFound:
        raise _not_found() from None
    return PlainTextResponse(
        to_markdown(conv),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="chat_{conv.id}.md"'},
    )


@router.get("/{conv_id}/export.json", response_model=Conversation)
async def export_json(conv_id: str, user: UserDep, store: StoreDep):
    try:
        conv = store.get(user.key, conv_id)
    except ConversationNotFound:
        raise _not_found() from None
    return Response(
        conv.model_dump_json(indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="chat_{conv.id}.json"'},
    )


@router.post(
    "/{conv_id}/turns",
    responses={200: {"content": {"text/event-stream": {}}, "description": "SSE event stream"}},
)
async def create_turn(
    conv_id: str,
    user: UserDep,
    store: StoreDep,
    client: ClientDep,
    settings: SettingsDep,
    message: Annotated[str, Form()] = "",
    turn_settings: Annotated[str, Form(alias="settings")] = "{}",
    files: Annotated[list[UploadFile] | None, File()] = None,
):
    """Run one chat turn and stream the result as Server-Sent Events."""
    try:
        parsed = TurnSettings.model_validate(json.loads(turn_settings))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"Invalid settings: {exc}") from exc

    uploads: list[Upload] = []
    img_formats = {f.lower() for f in settings.features.supported_img_formats}
    doc_formats = {f.lower() for f in settings.features.supported_data_formats}
    for f in files or []:
        name = f.filename or "upload"
        ext = extension(name)
        if ext in img_formats:
            kind = "image"
        elif ext in doc_formats:
            kind = "document"
        else:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"Unsupported file type: {name}")
        data = await f.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"File too large: {name}")
        uploads.append(Upload(name=name, data=data, kind=kind, content_type=f.content_type))

    if not message.strip() and not uploads:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Message is empty")

    try:
        store.get(user.key, conv_id)
    except ConversationNotFound:
        raise _not_found() from None

    lock = store.lock(user.key, conv_id)
    if lock.locked():
        raise HTTPException(status.HTTP_409_CONFLICT, "A reply is already being generated")

    async def events():
        async with lock:
            async for event in run_turn(
                client, store, user.key, conv_id, message.strip(), parsed, uploads
            ):
                yield event

    return sse_response(events())
