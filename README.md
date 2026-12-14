# LlamaChat

[![Docker Repository on Quay](https://quay.io/repository/marcocaimi/llamachat/status "Docker Repository on Quay")](https://quay.io/repository/marcocaimi/llamachat)

**LlamaChat** is a web app for chatting with LLMs served by an **OGX / Llama-Stack OpenAI-compatible** backend, with optional:
- **Agentic mode** (MCP connectors as tools)
- **RAG** (document ingestion with Docling, embeddings and vector store search)
- **Multimodal input** (images) and inline document context

It is built as a **backend-for-frontend**: a lean **FastAPI** service talks to OGX and exposes a small, UI-shaped API; a **React + shadcn/ui** single-page app sits on top of it.

## Screenshot

![LlamaChat Screenshot](assets/screenshot.png)

## Architecture

```
Browser (React + shadcn SPA)
   │  JSON + Server-Sent Events, same origin (/api/*)
   ▼
FastAPI BFF (backend/)  ── also serves the built SPA at /
   │  AsyncOgxClient, Docling (worker threads)
   ▼
OGX / Llama-Stack backend
```

- Only the BFF talks to OGX: the browser never sees the OGX URL, its API key or internal MCP server URLs.
- OGX responses are normalized into a small JSON event vocabulary, so the UI never handles SDK objects.
- In production a single container serves both the API and the UI on one port.

### Backend (`backend/app`)

| Path | Purpose |
|---|---|
| `main.py` | App factory, lifespan (shared `AsyncOgxClient`), error mapping, SPA hosting |
| `config.py` | Settings from `parameters.yaml` + `LLAMACHAT_*` env overrides |
| `deps.py` | Dependencies: current user, OGX client, conversation store, job registry |
| `api/meta.py` | `/api/config`, `/api/me`, `/api/health` |
| `api/catalog.py` | Models, providers, MCP connectors and their tools, vector stores |
| `api/chat.py` | Per-user conversations and streamed chat turns |
| `api/ingest.py` | Document ingestion jobs with streamed progress |
| `services/chat.py` | Builds the Responses API request (tools, attachments, continuity) and persists the turn |
| `services/events.py` | Normalizes Responses API output/stream events into UI events |
| `services/conversations.py` | Per-user JSON conversation store (atomic writes, validated ids) |
| `services/documents.py` | Docling conversion (cached converters) and chunking |
| `services/vectorio.py`, `services/ingest.py` | Vector store creation, batched embedding and insertion |
| `services/jobs.py` | In-process background job registry |

### Frontend (`frontend/src`)

| Path | Purpose |
|---|---|
| `routes/chat.tsx` | Chat view: message list, streaming, composer |
| `routes/ingest.tsx` | Document ingestion and collections |
| `components/control-panel.tsx` | Model, mode, MCP servers, RAG collections, system prompt, parameters |
| `components/app-sidebar.tsx` | Navigation and conversation list (rename, export, delete, import) |
| `components/chat/*` | Messages, Markdown rendering, inference stack (tool calls, usage) |
| `stores/settings.ts` | Chat settings persisted in `localStorage` |
| `stores/turns.ts` | In-flight turns (survive navigation) |
| `lib/api.ts`, `lib/api-types.ts` | Typed API client; types generated from the backend OpenAPI schema |
| `lib/sse.ts` | SSE parser for streamed POST responses |

## API

| Method & path | Purpose |
|---|---|
| `GET /api/config` | UI defaults (system prompt, sampling parameters, accepted formats) |
| `GET /api/me` | Current user |
| `GET /api/health` | Liveness and OGX reachability |
| `GET /api/models?type=llm\|embedding` | Models, filtered by `custom_metadata.model_type` |
| `GET /api/providers?api=vector_io` | Providers |
| `GET /api/connectors` · `GET /api/connectors/{id}/tools` | MCP connectors (`mcp::` prefix) and their tools |
| `GET /api/vector-stores` · `POST /api/vector-stores` | List / create collections |
| `GET/POST /api/conversations` · `POST /api/conversations/import` | List / create / import (exported JSON or legacy `[{role, content}]` files) |
| `GET/PATCH/DELETE /api/conversations/{id}` | Read / rename / delete |
| `GET /api/conversations/{id}/export.md` · `export.json` | Download |
| `POST /api/conversations/{id}/turns` | Run a turn (multipart: `message`, `settings` JSON, `files[]`), streamed as SSE |
| `POST /api/ingest` · `GET /api/ingest` · `GET /api/ingest/{id}` | Start / list / read ingestion jobs |
| `GET /api/ingest/{id}/events` | Job progress, streamed as SSE |

Interactive docs are available at `/docs` when the backend is running.

Turn events (one JSON object per SSE `data:` line):

```jsonc
{"type": "status", "message": "Converting report.pdf…"}
{"type": "text.delta", "delta": "..."}
{"type": "item", "item": {"kind": "mcp_call", "name": "...", "server": "...", "arguments": {}, "output": "...", "error": null}}
{"type": "usage", "usage": {"response_id": "...", "input_tokens": 1, "output_tokens": 2, "total_tokens": 3}}
{"type": "error", "message": "..."}
{"type": "done", "message": {...}}   // the persisted assistant message
```

Item kinds: `mcp_call`, `mcp_list_tools`, `file_search`, `web_search`, `function_call`, `reasoning`.

## Users and conversations

Conversations are stored per user as JSON files under `<history_dir>/users/<user-key>/<conversation-id>.json`.

The user is taken from a request header set by a **trusted authenticating reverse proxy** (`auth.user_header`, default `X-Forwarded-User`, as set by the OpenShift oauth-proxy). Requests without the header are served as `auth.default_user` (`local`), which suits single-user setups; set `auth.require_user: true` to reject them instead.

> The header is trusted as-is: when exposing the app to multiple users, make sure it is only reachable through the authenticating proxy, which must overwrite any client-supplied value.

Multi-turn continuity uses the Responses API `previous_response_id`, stored with each conversation. Imported conversations (which have no server-side thread) are replayed as input on their next turn.

Ingestion jobs are kept in memory, are private to the user who started them, and are dropped one hour after completion. Vector store collections are shared on the OGX backend.

## Configuration

Configuration is loaded from a YAML file (default `parameters.yaml`, selected with the `CONFIG_FILE` environment variable or a `.env` file). Any value can be overridden with an environment variable named `LLAMACHAT_<SECTION>__<KEY>`, e.g. `LLAMACHAT_OPENAI__API_KEY=...`.

| Key | Description |
|---|---|
| `openai.default_local_api` | OGX base URL (default `http://localhost:8321`) |
| `openai.api_key` | Bearer token sent to OGX (empty: none) |
| `openai.model` | Default LLM (the first available model is used if it does not exist) |
| `openai.stream` | Default streaming toggle |
| `openai.history_dir` | Conversation storage root (relative paths are resolved from the repository root) |
| `llm.system_prompt`, `llm.temperature`, `llm.timeout`, `llm.max_output_tokens` | Inference defaults |
| `llm.max_infer_iters`, `llm.max_tool_calls`, `llm.parallel_tool_calls` | Agentic defaults |
| `vectorstore.embedding_dimensions` | Fallback dimension for new collections when the embedding model does not advertise one |
| `vectorstore.embedding_batch_size`, `vectorstore.embedding_timeout` | Embedding batching and timeout |
| `features.supported_data_formats`, `features.supported_img_formats` | Accepted uploads |
| `auth.user_header`, `auth.default_user`, `auth.require_user` | User identification (see above) |
| `server.static_dir` | Built UI directory (default `frontend/dist`) |
| `server.cors_origins` | Extra CORS origins (not needed with the Vite dev proxy) |

## Backend requirements

The app targets **OGX 2.0.0** (`ogx-client==2.0.0`) and uses:

- `GET /v1/models`, `GET /v1/providers`
- `GET /v1alpha/admin/connectors`, `GET /v1alpha/admin/connectors/{id}/tools` (agentic mode)
- Responses API (`responses.create`) with `previous_response_id`; MCP tools reference registered connectors (`{"type": "mcp", "connector_id": ..., "server_label": ...}`) because OGX rejects MCP `server_url` values pointing to private addresses
- `vector_stores.list/create`, `embeddings.create`, `vector_io.insert` (RAG)

## Development

Requirements: Python 3.13 with [uv](https://docs.astral.sh/uv/), Node.js 22+, and a reachable OGX backend.

```bash
make install   # uv sync + npm install
make dev       # API on :8080 (auto-reload) + Vite on :5173 (proxies /api)
```

Open http://localhost:5173. Other targets:

```bash
make test      # backend pytest, frontend vitest + type check
make build     # build the UI into frontend/dist (then served by the API at /)
make gen-api   # regenerate frontend/src/lib/api-types.ts after changing backend schemas
```

Run the backend alone with `cd backend && uv run uvicorn app.main:app --port 8080`.

## Container

The multi-stage `Dockerfile` builds the UI with Node, installs the backend from `backend/uv.lock`, and starts a single `uvicorn` process on port 8000 serving both the API and the UI:

```bash
podman build -t llamachat .
podman run -p 8000:8000 \
  -e LLAMACHAT_OPENAI__DEFAULT_LOCAL_API=http://ogx:8321 \
  -v ./chat_histories:/projects/chat_histories:Z \
  llamachat
```

Override the configuration by mounting `/projects/parameters.yaml` or with `LLAMACHAT_*` variables. Persist `/projects/chat_histories` to keep conversations.
