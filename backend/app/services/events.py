"""Normalize OGX Responses API objects into the small JSON event vocabulary
consumed by the UI.

Stream events (one JSON object per SSE ``data:`` line)::

    {"type": "status", "message": str}
    {"type": "text.delta", "delta": str}
    {"type": "item", "item": {...}}          # tool call / tool list / reasoning
    {"type": "usage", "usage": {...}}
    {"type": "error", "message": str}
    {"type": "done", "message": {...}}       # the persisted assistant message
"""

from __future__ import annotations

import json
from typing import Any


def dump(obj: Any) -> Any:
    """Best-effort conversion of SDK models into JSON-serializable data."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: dump(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [dump(v) for v in obj]
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json", exclude_none=True)
        except Exception:
            pass
    if hasattr(obj, "value"):  # enums
        return obj.value
    return str(obj)


def _maybe_json(text: Any) -> Any:
    if not isinstance(text, str):
        return dump(text)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text


def _pretty(text: Any) -> str | None:
    if text is None:
        return None
    parsed = _maybe_json(text)
    if isinstance(parsed, (dict, list)):
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    return str(parsed)


def tool_parameters(schema: dict | None) -> list[dict[str, Any]]:
    if not isinstance(schema, dict):
        return []
    required = set(schema.get("required") or [])
    return [
        {
            "name": name,
            "type": str(info.get("type", "unknown")) if isinstance(info, dict) else "unknown",
            "description": info.get("description") if isinstance(info, dict) else None,
            "required": name in required,
        }
        for name, info in (schema.get("properties") or {}).items()
    ]


def normalize_item(item: Any) -> dict[str, Any]:
    """Convert a non-message output item into a UI item."""
    item_type = getattr(item, "type", None) or "unknown"
    item_id = getattr(item, "id", None)

    match item_type:
        case "mcp_call":
            return {
                "kind": "mcp_call",
                "id": item_id,
                "name": getattr(item, "name", None),
                "server": getattr(item, "server_label", None),
                "arguments": _maybe_json(getattr(item, "arguments", None)),
                "output": _pretty(getattr(item, "output", None)),
                "error": dump(getattr(item, "error", None)),
            }
        case "mcp_list_tools":
            tools = getattr(item, "tools", None) or []
            return {
                "kind": "mcp_list_tools",
                "id": item_id,
                "server": getattr(item, "server_label", None),
                "tools": [
                    {
                        "name": getattr(t, "name", None),
                        "description": (getattr(t, "description", None) or "").strip() or None,
                        "parameters": tool_parameters(getattr(t, "input_schema", None)),
                    }
                    for t in tools
                ],
            }
        case "file_search_call":
            return {
                "kind": "file_search",
                "id": item_id,
                "status": dump(getattr(item, "status", None)),
                "queries": list(getattr(item, "queries", None) or []),
                "results": dump(getattr(item, "results", None) or []),
            }
        case "web_search_call":
            return {
                "kind": "web_search",
                "id": item_id,
                "status": dump(getattr(item, "status", None)),
                "action": dump(getattr(item, "action", None)),
            }
        case "function_call":
            return {
                "kind": "function_call",
                "id": item_id,
                "name": getattr(item, "name", None),
                "arguments": _maybe_json(getattr(item, "arguments", None)),
            }
        case "reasoning":
            parts = [s.text for s in (getattr(item, "summary", None) or []) if getattr(s, "text", None)]
            parts += [c.text for c in (getattr(item, "content", None) or []) if getattr(c, "text", None)]
            return {"kind": "reasoning", "id": item_id, "text": "\n\n".join(parts)}
        case _:
            return {"kind": item_type, "id": item_id, "raw": dump(item)}


def message_text(item: Any) -> str:
    text = ""
    for content in getattr(item, "content", None) or []:
        match getattr(content, "type", None):
            case "output_text":
                text += content.text or ""
            case "refusal":
                text += content.refusal or ""
    return text


def usage_of(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    return {
        "response_id": getattr(response, "id", None),
        "model": getattr(response, "model", None),
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }


def exception_message(exc: BaseException) -> str:
    """Readable message for SDK/transport exceptions (no raw HTTP dumps)."""
    status = getattr(exc, "status", None) or getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    message = None
    if isinstance(body, (bytes, str)):
        parsed = _maybe_json(body.decode("utf-8", "replace") if isinstance(body, bytes) else body)
        if isinstance(parsed, dict):
            err = parsed.get("error") if isinstance(parsed.get("error"), dict) else parsed
            message = err.get("message") or err.get("detail")
        elif isinstance(parsed, str) and parsed.strip():
            message = parsed.strip()
    elif isinstance(body, dict):
        message = (body.get("error") or {}).get("message") if isinstance(body.get("error"), dict) else body.get("message")
    message = message or getattr(exc, "message", None) or getattr(exc, "reason", None) or str(exc)
    message = str(message) or exc.__class__.__name__
    return f"Backend error ({status}): {message}" if status else message


def response_error(response: Any) -> str | None:
    """Extract an error message from a failed/incomplete response, if any."""
    error = getattr(response, "error", None)
    if error:
        return getattr(error, "message", None) or str(error)
    if getattr(response, "status", None) == "failed":
        return "The model failed to produce a response."
    return None


def events_from_response(response: Any) -> list[dict[str, Any]]:
    """Events for a complete (non-streamed) response."""
    events: list[dict[str, Any]] = []
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) == "message":
            text = message_text(item)
            if text:
                events.append({"type": "text.delta", "delta": text})
        else:
            events.append({"type": "item", "item": normalize_item(item)})
    err = response_error(response)
    if err:
        events.append({"type": "error", "message": err})
    events.append({"type": "usage", "usage": usage_of(response)})
    return events


def events_from_stream_event(event: Any) -> list[dict[str, Any]]:
    """Events for a single streamed Responses API event."""
    match getattr(event, "type", None):
        case "response.output_text.delta":
            return [{"type": "text.delta", "delta": event.delta or ""}]
        case "response.refusal.delta":
            return [{"type": "text.delta", "delta": getattr(event, "delta", "") or ""}]
        case "response.output_item.done":
            if getattr(event.item, "type", None) != "message":
                return [{"type": "item", "item": normalize_item(event.item)}]
        case "response.completed" | "response.incomplete" | "response.failed":
            out = []
            err = response_error(event.response)
            if err:
                out.append({"type": "error", "message": err})
            out.append({"type": "usage", "usage": usage_of(event.response)})
            return out
        case "error":
            return [{"type": "error", "message": getattr(event, "message", None) or "Stream error"}]
    return []
