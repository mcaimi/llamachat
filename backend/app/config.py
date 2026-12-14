"""Application settings.

Values are loaded from a YAML file (``parameters.yaml`` by default, selectable
through the ``CONFIG_FILE`` environment variable or a ``.env`` file) and can be
overridden with environment variables prefixed by ``LLAMACHAT_`` using ``__``
as the nesting delimiter, e.g. ``LLAMACHAT_OPENAI__API_KEY=secret``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent


def _resolve_config_file() -> Path:
    """Find the YAML config file: env var > .env > parameters.yaml."""
    name = os.environ.get("CONFIG_FILE")
    if not name:
        for env_file in (Path.cwd() / ".env", PROJECT_DIR / ".env"):
            if env_file.is_file():
                name = dotenv_values(env_file).get("CONFIG_FILE")
                if name:
                    break
    name = name or "parameters.yaml"
    path = Path(name)
    if path.is_absolute():
        return path
    for base in (Path.cwd(), PROJECT_DIR):
        if (base / path).is_file():
            return base / path
    return Path.cwd() / path


class VectorStoreSettings(BaseModel):
    score: float = 0.6
    max_objects: int = 10
    embedding_dimensions: int = 768
    embedding_timeout: int = 3600
    embedding_batch_size: int = 32


class OpenAISettings(BaseModel):
    default_local_api: str = "http://localhost:8321"
    api_key: str = ""
    history_dir: str = "chat_histories"
    model: str = ""
    stream: bool = True


class FeatureSettings(BaseModel):
    enable_rag: bool = False
    supported_data_formats: list[str] = Field(
        default_factory=lambda: ["pdf", "xlsx", "docx", "md", "html"]
    )
    supported_img_formats: list[str] = Field(default_factory=lambda: ["jpg", "png"])


class LLMSettings(BaseModel):
    temperature: float = 0.8
    timeout: int = 120
    max_output_tokens: int = 1024
    max_infer_iters: int = 5
    max_tool_calls: int = 5
    parallel_tool_calls: bool = False
    system_prompt: str = "You are a helpful assistant."


class AuthSettings(BaseModel):
    # Header carrying the authenticated user, set by a trusted reverse proxy
    # (e.g. the OpenShift oauth-proxy sets X-Forwarded-User / X-Forwarded-Email).
    user_header: str = "X-Forwarded-User"
    # User assigned to requests without the header (local/single-user setups).
    default_user: str = "local"
    # When true, requests without the header are rejected with 401.
    require_user: bool = False


class ServerSettings(BaseModel):
    # Directory holding the built frontend; served at "/" when it exists.
    static_dir: str = str(PROJECT_DIR / "frontend" / "dist")
    # Extra origins allowed by CORS (not needed when using the Vite dev proxy).
    cors_origins: list[str] = Field(default_factory=list)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLAMACHAT_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    vectorstore: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    features: FeatureSettings = Field(default_factory=FeatureSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_source = YamlConfigSettingsSource(
            settings_cls, yaml_file=_resolve_config_file()
        )
        return (init_settings, env_settings, yaml_source)

    @property
    def accepted_formats(self) -> list[str]:
        return [
            *self.features.supported_img_formats,
            *self.features.supported_data_formats,
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
