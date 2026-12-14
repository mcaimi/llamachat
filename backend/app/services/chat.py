"""One chat turn: build the Responses API request, run it, emit UI events and
persist the conversation."""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from app.schemas import Attachment, Conversation, Message, TurnSettings, Usage
from app.services import documents
from app.services.conversations import ConversationStore, now_iso, title_from
from app.services.events import (
    events_from_response,
    events_from_stream_event,
    exception_message,
)

log = logging.getLogger(__name__)

AGENT_SUFFIX = " You have tools available that you can use to respond to the user."

INCLUDE = [
    "web_search_call.action.sources",
    "code_interpreter_call.outputs",
    "computer_call_output.output.image_url",
    "file_search_call.results",
    "message.input_image.image_url",
    "message.output_text.logprobs",
    "reasoning.encrypted_content",
]


@dataclass
class Upload:
    name: str
    data: bytes
    kind: str  # "image" | "document"
    content_type: str | None = None


def extension(name: str) -> str:
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def image_data_url(upload: Upload) -> str:
    mime = upload.content_type
    if not mime or not mime.startswith("image/"):
        mime = mimetypes.guess_type(upload.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(upload.data).decode('ascii')}"


async def build_tools(client, settings: TurnSettings) -> list[dict[str, Any]] | None:
    if settings.mode != "agent":
        return None
    tools: list[dict[str, Any]] = []
    if settings.mcp_connectors:
        connectors = await client.connectors.connectors_v1alpha_admin_connectors_get()
        by_id = {c.connector_id: c for c in connectors or []}
        for connector_id in settings.mcp_connectors:
            connector = by_id.get(connector_id)
            if connector is None:
                raise ValueError(f"Unknown MCP connector '{connector_id}'")
            # Reference the registered connector instead of its URL: the server
            # rejects MCP server_url values pointing to private addresses.
            tools.append(
                {
                    "type": "mcp",
                    "connector_id": connector.connector_id,
                    "server_label": connector.server_label,
                }
            )
    if settings.vector_store_ids:
        tools.append({"type": "file_search", "vector_store_ids": settings.vector_store_ids})
    return tools or None


def build_instructions(settings: TurnSettings) -> str:
    prompt = settings.system_prompt.strip()
    if settings.mode == "agent":
        return (prompt + AGENT_SUFFIX).strip()
    return prompt


def history_input(conv: Conversation) -> list[dict[str, Any]]:
    """Prior messages as input items, used when no server-side thread exists."""
    return [
        {"role": m.role, "content": m.content}
        for m in conv.messages
        if m.role in ("user", "assistant") and m.content and not m.error
    ]


async def run_turn(
    client,
    store: ConversationStore,
    user_key: str,
    conv_id: str,
    text: str,
    settings: TurnSettings,
    uploads: list[Upload],
) -> AsyncIterator[dict[str, Any]]:
    conv = store.get(user_key, conv_id)
    replay = history_input(conv) if not conv.last_response_id else []

    # Attachments -> content parts
    context_parts: list[str] = []
    for up in (u for u in uploads if u.kind == "document"):
        yield {"type": "status", "message": f"Converting {up.name}…"}
        try:
            md = await asyncio.to_thread(
                documents.to_markdown, documents.UploadedDocument(up.name, up.data)
            )
        except Exception as exc:  # noqa: BLE001 - reported to the UI
            log.exception("Document conversion failed")
            yield {"type": "error", "message": f"Could not convert {up.name}: {exc}"}
            return
        context_parts.append(f"<document name=\"{up.name}\">\n{md}\n</document>")
    if context_parts:
        yield {"type": "status", "message": "Documents converted"}

    prompt_text = text
    if context_parts:
        prompt_text += (
            "\n\nUse the following documents as context to answer:\n\n" + "\n\n".join(context_parts)
        )
    content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt_text}]
    content += [
        {"type": "input_image", "image_url": image_data_url(u)}
        for u in uploads
        if u.kind == "image"
    ]

    # Persist the user message right away.
    user_msg = Message(
        role="user",
        content=text,
        created_at=now_iso(),
        attachments=[Attachment(name=u.name, kind=u.kind) for u in uploads],  # type: ignore[arg-type]
    )
    conv.messages.append(user_msg)
    if conv.title == "New chat":
        conv.title = title_from(text or (uploads[0].name if uploads else ""))
    store.save(user_key, conv)

    answer = ""
    items: list[dict[str, Any]] = []
    usage: dict[str, Any] | None = None
    error: str | None = None
    completed_id: str | None = None

    def record(event: dict[str, Any]) -> None:
        nonlocal answer, usage, error, completed_id
        match event["type"]:
            case "text.delta":
                answer += event["delta"]
            case "item":
                items.append(event["item"])
            case "usage":
                usage = event["usage"]
                completed_id = usage.get("response_id")
            case "error":
                error = event["message"]

    def finalize(interrupted: bool = False) -> Message:
        msg = Message(
            role="assistant",
            content=answer,
            created_at=now_iso(),
            items=items,
            usage=Usage(**usage) if usage else None,
            error=error,
            interrupted=interrupted,
        )
        conv.messages.append(msg)
        # Only a completed turn advances the server-side thread; failed or
        # interrupted turns leave it on the last good response.
        if completed_id and not error and not interrupted:
            conv.last_response_id = completed_id
        store.save(user_key, conv)
        return msg

    stream = None
    try:
        tools = await build_tools(client, settings)
        request: dict[str, Any] = {
            "model": settings.model,
            "instructions": build_instructions(settings),
            "input": [*replay, {"role": "user", "content": content}],
            "previous_response_id": conv.last_response_id,
            "include": INCLUDE,
            "temperature": settings.temperature,
            "max_output_tokens": settings.max_output_tokens,
            "max_infer_iters": settings.max_infer_iters,
            "stream": settings.stream,
        }
        if tools:
            request["tools"] = tools
            request["max_tool_calls"] = settings.max_tool_calls
            request["parallel_tool_calls"] = settings.parallel_tool_calls

        response = await client.responses.create(
            _request_timeout=float(settings.timeout), **request
        )
        if settings.stream:
            stream = response
            async for raw in stream:
                for event in events_from_stream_event(raw):
                    record(event)
                    yield event
        else:
            for event in events_from_response(response):
                record(event)
                yield event
    except (asyncio.CancelledError, GeneratorExit):
        finalize(interrupted=True)
        if stream is not None:
            await asyncio.shield(stream.close())
        raise
    except Exception as exc:  # noqa: BLE001 - reported to the UI
        log.exception("Turn failed")
        error = exception_message(exc)
        yield {"type": "error", "message": error}

    msg = finalize()
    yield {"type": "done", "message": msg.model_dump(mode="json")}
