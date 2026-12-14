"""In-process registry for long-running background jobs (document ingestion).

Jobs live in memory and are owned by a user. Progress events are appended to
the job and can be followed by any number of subscribers. Finished jobs are
evicted after ``retention_seconds``. This is adequate for a single replica.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.schemas import JobEvent, JobInfo
from app.services.conversations import now_iso


@dataclass
class Job:
    id: str
    owner: str
    files: list[str]
    created_at: str = field(default_factory=now_iso)
    status: str = "pending"
    events: list[JobEvent] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    finished_at: float | None = None
    task: asyncio.Task | None = None
    _changed: asyncio.Condition = field(default_factory=asyncio.Condition)

    @property
    def finished(self) -> bool:
        return self.status in ("succeeded", "failed")

    async def emit(
        self,
        stage: str,
        message: str,
        progress: float | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        async with self._changed:
            self.events.append(
                JobEvent(seq=len(self.events), stage=stage, message=message, progress=progress, data=data)
            )
            self._changed.notify_all()

    async def _finish(self, status: str, result=None, error: str | None = None) -> None:
        async with self._changed:
            self.status = status
            self.result = result
            self.error = error
            self.finished_at = time.monotonic()
            self._changed.notify_all()

    def info(self) -> JobInfo:
        return JobInfo(
            id=self.id,
            status=self.status,  # type: ignore[arg-type]
            created_at=self.created_at,
            files=self.files,
            events=list(self.events),
            result=self.result,
            error=self.error,
        )

    async def follow(self, after: int = -1) -> AsyncIterator[JobEvent | JobInfo]:
        """Yield events with ``seq > after`` as they arrive, then the final job info."""
        cursor = after + 1
        while True:
            async with self._changed:
                while cursor >= len(self.events) and not self.finished:
                    await self._changed.wait()
                pending = self.events[cursor:]
                finished = self.finished
            for event in pending:
                yield event
            cursor += len(pending)
            if finished and cursor >= len(self.events):
                yield self.info()
                return


class JobRegistry:
    def __init__(self, retention_seconds: int = 3600) -> None:
        self.retention_seconds = retention_seconds
        self._jobs: dict[str, Job] = {}

    def _evict(self) -> None:
        now = time.monotonic()
        for job_id, job in list(self._jobs.items()):
            if job.finished_at and now - job.finished_at > self.retention_seconds:
                del self._jobs[job_id]

    def start(
        self, owner: str, files: list[str], work: Callable[[Job], Awaitable[dict[str, Any]]]
    ) -> Job:
        self._evict()
        job = Job(id=uuid.uuid4().hex, owner=owner, files=files)
        self._jobs[job.id] = job

        async def runner() -> None:
            job.status = "running"
            try:
                result = await work(job)
            except Exception as exc:  # noqa: BLE001 - surfaced to the user
                await job.emit("error", str(exc))
                await job._finish("failed", error=str(exc))
            else:
                await job._finish("succeeded", result=result)

        job.task = asyncio.create_task(runner())
        return job

    def get(self, owner: str, job_id: str) -> Job | None:
        job = self._jobs.get(job_id)
        return job if job and job.owner == owner else None

    def list(self, owner: str) -> list[Job]:
        self._evict()
        jobs = [j for j in self._jobs.values() if j.owner == owner]
        return sorted(jobs, key=lambda j: j.created_at, reverse=True)

    async def shutdown(self) -> None:
        tasks = [j.task for j in self._jobs.values() if j.task and not j.task.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
