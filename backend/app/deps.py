"""FastAPI dependencies shared by the API routers."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from app.config import Settings, get_settings
from app.services.conversations import ConversationStore
from app.services.jobs import JobRegistry


@dataclass(frozen=True)
class User:
    id: str
    # Filesystem-safe, collision-resistant key derived from the user id.
    key: str


def user_key(user_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", user_id).strip("._-")[:48] or "user"
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:10]
    return f"{slug}-{digest}"


SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_current_user(request: Request, settings: SettingsDep) -> User:
    """Resolve the caller from the trusted proxy header (or the default user)."""
    raw = request.headers.get(settings.auth.user_header, "").strip()
    if not raw:
        if settings.auth.require_user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"Missing {settings.auth.user_header} header",
            )
        raw = settings.auth.default_user
    return User(id=raw, key=user_key(raw))


def get_client(request: Request):
    return request.app.state.ogx


def get_store(request: Request) -> ConversationStore:
    return request.app.state.conversations


def get_jobs(request: Request) -> JobRegistry:
    return request.app.state.jobs


UserDep = Annotated[User, Depends(get_current_user)]
ClientDep = Annotated[object, Depends(get_client)]
StoreDep = Annotated[ConversationStore, Depends(get_store)]
JobsDep = Annotated[JobRegistry, Depends(get_jobs)]
