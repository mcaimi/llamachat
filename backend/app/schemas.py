"""Request/response models exposed by the API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

# --- catalog -----------------------------------------------------------------


class ModelInfo(BaseModel):
    id: str
    type: str | None = None
    provider_id: str | None = None
    embedding_dimension: int | None = None


class ProviderInfo(BaseModel):
    provider_id: str
    api: str


class ConnectorInfo(BaseModel):
    connector_id: str
    server_label: str
    description: str | None = None


class ToolParameter(BaseModel):
    name: str
    type: str = "unknown"
    description: str | None = None
    required: bool = False


class ToolInfo(BaseModel):
    name: str
    description: str | None = None
    parameters: list[ToolParameter] = Field(default_factory=list)


class VectorStoreInfo(BaseModel):
    id: str
    name: str | None = None
    embedding_model: str | None = None
    embedding_dimension: int | None = None
    file_counts: dict[str, Any] | None = None
    created_at: int | None = None


class VectorStoreCreate(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    embedding_model: str
    provider_id: str
    embedding_dimension: int | None = None


# --- app config / identity -----------------------------------------------------


class UiDefaults(BaseModel):
    model: str
    system_prompt: str
    stream: bool
    temperature: float
    max_output_tokens: int
    max_infer_iters: int
    max_tool_calls: int
    parallel_tool_calls: bool
    timeout: int


class AppConfig(BaseModel):
    defaults: UiDefaults
    supported_img_formats: list[str]
    supported_data_formats: list[str]
    enable_rag: bool


class Me(BaseModel):
    id: str


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    backend_reachable: bool


# --- chat ----------------------------------------------------------------------


class TurnSettings(BaseModel):
    """Per-turn inference settings, sent by the UI with every message."""

    model: str = Field(min_length=1)
    mode: Literal["chat", "agent"] = "chat"
    system_prompt: str = ""
    stream: bool = True
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=1024, ge=16)
    max_infer_iters: int = Field(default=5, ge=1, le=100)
    max_tool_calls: int = Field(default=5, ge=1, le=100)
    parallel_tool_calls: bool = False
    timeout: int = Field(default=120, ge=10, le=3600)
    mcp_connectors: list[str] = Field(default_factory=list)
    vector_store_ids: list[str] = Field(default_factory=list)


class Attachment(BaseModel):
    name: str
    kind: Literal["image", "document"]


class Usage(BaseModel):
    response_id: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str
    created_at: str | None = None
    attachments: list[Attachment] = Field(default_factory=list)
    # Tool calls, tool listings and reasoning produced while answering.
    items: list[dict[str, Any]] = Field(default_factory=list)
    usage: Usage | None = None
    error: str | None = None
    interrupted: bool = False


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


class Conversation(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    last_response_id: str | None = None
    messages: list[Message] = Field(default_factory=list)


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=200)


class ConversationUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=200)


# --- ingestion -------------------------------------------------------------------


class IngestOptions(BaseModel):
    embedding_model: str = Field(min_length=1)
    provider_id: str = Field(min_length=1)
    # Either reuse an existing vector store or create a new one with this name.
    vector_store_id: str | None = None
    new_collection_name: str | None = Field(default=None, max_length=128)
    do_ocr: bool = False
    do_table_structure: bool = True
    pdf_backend: Literal["pypdfium", "docling_parse_v4"] = "pypdfium"


class JobEvent(BaseModel):
    seq: int
    stage: str
    message: str
    progress: float | None = None
    data: dict[str, Any] | None = None


class JobInfo(BaseModel):
    id: str
    status: Literal["pending", "running", "succeeded", "failed"]
    created_at: str
    files: list[str]
    events: list[JobEvent]
    result: dict[str, Any] | None = None
    error: str | None = None
