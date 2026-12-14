"""Per-user conversation persistence as JSON files.

Layout: ``<history_dir>/users/<user_key>/<conversation_id>.json``.
Writes are atomic (temp file + rename) and conversation ids are validated, so
user input never reaches the filesystem as a path.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas import Conversation, ConversationSummary, Message

_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ConversationNotFound(Exception):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def title_from(text: str, limit: int = 60) -> str:
    line = " ".join(text.split())
    if not line:
        return "New chat"
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"


class ConversationStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    # --- paths -------------------------------------------------------------

    def _user_dir(self, user_key: str, create: bool = False) -> Path:
        if not _KEY_RE.match(user_key):
            raise ValueError("Invalid user key")
        path = self.root / "users" / user_key
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def _path(self, user_key: str, conv_id: str, create: bool = False) -> Path:
        if not _ID_RE.match(conv_id):
            raise ConversationNotFound(conv_id)
        return self._user_dir(user_key, create=create) / f"{conv_id}.json"

    def lock(self, user_key: str, conv_id: str) -> asyncio.Lock:
        return self._locks.setdefault((user_key, conv_id), asyncio.Lock())

    # --- io ----------------------------------------------------------------

    def _write(self, path: Path, conv: Conversation) -> None:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(conv.model_dump_json(indent=2))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def list(self, user_key: str) -> list[ConversationSummary]:
        user_dir = self._user_dir(user_key)
        if not user_dir.is_dir():
            return []
        summaries = []
        for path in user_dir.glob("*.json"):
            if not _ID_RE.match(path.stem):
                continue
            try:
                conv = Conversation.model_validate_json(path.read_text("utf-8"))
            except Exception:
                continue
            summaries.append(
                ConversationSummary(
                    id=conv.id,
                    title=conv.title,
                    created_at=conv.created_at,
                    updated_at=conv.updated_at,
                    message_count=len(conv.messages),
                )
            )
        summaries.sort(key=lambda s: s.updated_at, reverse=True)
        return summaries

    def get(self, user_key: str, conv_id: str) -> Conversation:
        path = self._path(user_key, conv_id)
        if not path.is_file():
            raise ConversationNotFound(conv_id)
        return Conversation.model_validate_json(path.read_text("utf-8"))

    def save(self, user_key: str, conv: Conversation) -> Conversation:
        conv.updated_at = now_iso()
        self._write(self._path(user_key, conv.id, create=True), conv)
        return conv

    def create(
        self,
        user_key: str,
        title: str | None = None,
        messages: list[Message] | None = None,
    ) -> Conversation:
        ts = now_iso()
        conv = Conversation(
            id=uuid.uuid4().hex,
            title=title or "New chat",
            created_at=ts,
            updated_at=ts,
            messages=messages or [],
        )
        return self.save(user_key, conv)

    def delete(self, user_key: str, conv_id: str) -> None:
        path = self._path(user_key, conv_id)
        if not path.is_file():
            raise ConversationNotFound(conv_id)
        path.unlink()
        self._locks.pop((user_key, conv_id), None)

    def import_document(self, user_key: str, raw: bytes, title: str | None) -> Conversation:
        """Import an exported conversation or a legacy ``[{role, content}]`` file."""
        doc: Any = json.loads(raw.decode("utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("messages"), list):
            items = doc["messages"]
            title = title or doc.get("title")
        elif isinstance(doc, list):
            items = doc
        else:
            raise ValueError("Unrecognized chat history format.")

        messages: list[Message] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            role, content = item.get("role"), item.get("content")
            if role not in ("user", "assistant") or not isinstance(content, str):
                continue
            try:
                messages.append(Message.model_validate(item))
            except Exception:
                messages.append(Message(role=role, content=content))
        if not messages:
            raise ValueError("No messages found in the uploaded file.")

        first_user = next((m.content for m in messages if m.role == "user"), "")
        # No server-side response id exists for imported messages: the next turn
        # replays them as input to rebuild the context.
        return self.create(user_key, title=title or title_from(first_user), messages=messages)


def to_markdown(conv: Conversation) -> str:
    out = [f"# {conv.title}\n"]
    for msg in conv.messages:
        if msg.role == "system":
            continue
        out.append(f"### {msg.role.capitalize()}\n")
        if msg.attachments:
            names = ", ".join(a.name for a in msg.attachments)
            out.append(f"_Attachments: {names}_\n")
        out.append(f"{msg.content}\n")
    return "\n".join(out)
