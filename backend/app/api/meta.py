"""App configuration, identity and health endpoints."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter

from app.deps import ClientDep, SettingsDep, UserDep
from app.schemas import AppConfig, Health, Me, UiDefaults

router = APIRouter(tags=["meta"])


@router.get("/config", response_model=AppConfig)
async def get_config(settings: SettingsDep, _: UserDep):
    llm = settings.llm
    return AppConfig(
        defaults=UiDefaults(
            model=settings.openai.model,
            system_prompt=llm.system_prompt,
            stream=settings.openai.stream,
            temperature=llm.temperature,
            max_output_tokens=llm.max_output_tokens,
            max_infer_iters=llm.max_infer_iters,
            max_tool_calls=llm.max_tool_calls,
            parallel_tool_calls=llm.parallel_tool_calls,
            timeout=llm.timeout,
        ),
        supported_img_formats=settings.features.supported_img_formats,
        supported_data_formats=settings.features.supported_data_formats,
        enable_rag=settings.features.enable_rag,
    )


@router.get("/me", response_model=Me)
async def me(user: UserDep):
    return Me(id=user.id)


@router.get("/health", response_model=Health)
async def health(client: ClientDep):
    try:
        await asyncio.wait_for(client.models.list(), timeout=5)
        reachable = True
    except Exception:
        reachable = False
    return Health(
        status="ok" if reachable else "degraded",
        backend_reachable=reachable,
    )
