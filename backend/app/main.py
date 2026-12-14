"""FastAPI application: backend-for-frontend for the LlamaChat UI."""

from __future__ import annotations

import logging
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from ogx_client import AsyncOgxClient
from ogx_client._exceptions import APIConnectionError, APIStatusError, OgxClientError
from ogx_client.exceptions import ApiException

from app.api import catalog, chat, ingest, meta
from app.config import PROJECT_DIR, Settings, get_settings
from app.services.conversations import ConversationStore
from app.services.events import exception_message
from app.services.jobs import JobRegistry

# The generated SDK models emit noisy serializer warnings for union inputs.
warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)

log = logging.getLogger("llamachat")


def _history_root(settings: Settings) -> Path:
    path = Path(settings.openai.history_dir)
    return path if path.is_absolute() else PROJECT_DIR / path


def create_app(settings: Settings | None = None, client=None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        root = _history_root(settings)
        root.mkdir(parents=True, exist_ok=True)
        app.state.conversations = ConversationStore(root)
        app.state.jobs = JobRegistry()
        app.state.ogx = client or AsyncOgxClient(
            base_url=settings.openai.default_local_api,
            api_key=settings.openai.api_key or None,
        )
        log.info("Using OGX backend at %s", settings.openai.default_local_api)
        try:
            yield
        finally:
            await app.state.jobs.shutdown()
            if client is None:
                close = getattr(app.state.ogx, "close", None)
                if close:
                    result = close()
                    if hasattr(result, "__await__"):
                        await result

    app = FastAPI(title="LlamaChat", version="0.3", lifespan=lifespan)
    app.dependency_overrides[get_settings] = lambda: settings

    if settings.server.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.server.cors_origins,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.exception_handler(APIStatusError)
    @app.exception_handler(ApiException)
    async def upstream_status_error(_: Request, exc: Exception):
        code = int(getattr(exc, "status_code", None) or getattr(exc, "status", None) or 502)
        status_code = code if 400 <= code < 500 else 502
        return JSONResponse({"detail": exception_message(exc)}, status_code=status_code)

    @app.exception_handler(APIConnectionError)
    @app.exception_handler(httpx.TransportError)
    @app.exception_handler(OgxClientError)
    async def upstream_unreachable(_: Request, exc: Exception):
        return JSONResponse({"detail": f"Backend unreachable: {exc}"}, status_code=502)

    for router in (meta.router, catalog.router, chat.router, ingest.router):
        app.include_router(router, prefix="/api")

    _mount_frontend(app, Path(settings.server.static_dir))
    return app


def _mount_frontend(app: FastAPI, static_dir: Path) -> None:
    """Serve the built SPA, falling back to index.html for client-side routes."""
    index = static_dir / "index.html"
    if not index.is_file():
        log.info("No frontend build at %s; serving the API only", static_dir)
        return

    assets = static_dir / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    root = static_dir.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str):
        if path.startswith("api/"):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        candidate = (static_dir / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(root):
            return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


app = create_app()
