from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Callable, Literal

from app.schemas import JobStatusResponse, TranscriptionResult, TranscriptionSegment


@dataclass
class _JobRecord:
    job_id: str
    engine: str
    language_requested: str
    status: Literal["queued", "processing", "completed", "failed"]
    created_at: float
    finished_at: float | None = None
    result: TranscriptionResult | None = None
    error_code: str | None = None
    message: str | None = None


class JobStore:
    def __init__(
        self,
        ttl_sec: int = 900,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._ttl_sec = max(1, int(ttl_sec))
        self._clock = clock
        self._jobs: dict[str, _JobRecord] = {}

    def create_job(self, engine: str, language_requested: str) -> str:
        self.cleanup_expired()
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        self._jobs[job_id] = _JobRecord(
            job_id=job_id,
            engine=engine,
            language_requested=language_requested,
            status="queued",
            created_at=self._clock(),
        )
        return job_id

    def set_processing(self, job_id: str) -> None:
        rec = self._jobs.get(job_id)
        if rec is not None:
            rec.status = "processing"

    def set_completed(
        self,
        job_id: str,
        result: TranscriptionResult,
        text_override: str | None = None,
        segments_override: list[TranscriptionSegment] | None = None,
    ) -> None:
        rec = self._jobs.get(job_id)
        if rec is None:
            return
        if text_override is not None or segments_override is not None:
            result = result.model_copy(
                update={
                    "text": result.text if text_override is None else text_override,
                    "segments": (
                        result.segments
                        if segments_override is None
                        else segments_override
                    ),
                }
            )
        rec.status = "completed"
        rec.result = result
        rec.finished_at = self._clock()

    def set_failed(self, job_id: str, error_code: str, message: str) -> None:
        rec = self._jobs.get(job_id)
        if rec is None:
            return
        rec.status = "failed"
        rec.error_code = error_code
        rec.message = message
        rec.finished_at = self._clock()

    def get_job(self, job_id: str) -> JobStatusResponse | None:
        self.cleanup_expired()
        rec = self._jobs.get(job_id)
        if rec is None:
            return None
        elapsed = max(0.0, round(self._clock() - rec.created_at, 3))
        if rec.status == "completed" and rec.result is not None:
            return JobStatusResponse(
                success=True,
                job_id=rec.job_id,
                status="completed",
                engine=rec.engine,
                language_requested=rec.language_requested,
                language_detected=rec.result.language_detected,
                text=rec.result.text,
                segments=rec.result.segments,
                duration_sec=rec.result.duration_sec,
                processing_sec=rec.result.processing_sec,
                elapsed_sec=elapsed,
            )
        if rec.status == "failed":
            return JobStatusResponse(
                success=False,
                job_id=rec.job_id,
                status="failed",
                engine=rec.engine,
                language_requested=rec.language_requested,
                elapsed_sec=elapsed,
                error_code=rec.error_code or "TRANSCRIPTION_FAILED",
                message=rec.message or "Transcription failed.",
            )
        return JobStatusResponse(
            success=True,
            job_id=rec.job_id,
            status=rec.status,
            engine=rec.engine,
            language_requested=rec.language_requested,
            elapsed_sec=elapsed,
        )

    def cleanup_expired(self) -> int:
        now = self._clock()
        expired = [
            job_id
            for job_id, rec in self._jobs.items()
            if rec.finished_at is not None and (now - rec.finished_at) >= self._ttl_sec
        ]
        for job_id in expired:
            del self._jobs[job_id]
        return len(expired)
