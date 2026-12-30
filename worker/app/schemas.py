from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class LanguageEntry(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    code: str
    label: str
    native_label: str = Field(alias="nativeLabel")
    enabled: bool = True
    aliases: list[str] = Field(default_factory=list)


class EngineConfig(BaseModel):
    id: str
    type: str
    name: str
    family: str
    enabled: bool = True
    heavy: bool = True
    device: str = "auto"
    model: str | None = None
    model_size: str | None = None
    ws_url: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    model_dir: str | None = None
    languages: list[str] = Field(default_factory=list)
    preload: bool = False
    options: dict[str, Any] = Field(default_factory=dict)


class WorkerSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    api_token: str | None = None
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    max_upload_mb: int = 95
    job_ttl_sec: int = 900
    max_loaded_heavy_models: int = 1
    max_concurrent_ws: int = 1
    offline_mode: bool = False
    serve_frontend_dist: str | None = None
    models_dir: str | None = None
    languages_path: Path
    engines_path: Path
    default_engine: str | None = None
    opencc_available: bool = False


class EngineCapability(BaseModel):
    id: str
    name: str
    family: str
    status: str
    available: bool
    reason: str | None = None
    supports_file: bool = True
    supports_realtime: bool = True
    realtime_mode: Literal["native-streaming", "2pass", "vad-chunked", "none"] = (
        "vad-chunked"
    )
    languages: list[str] = Field(default_factory=list)
    loaded: bool = False
    heavy: bool = True


class TranscriptionSegment(BaseModel):
    start: float
    end: float
    text: str
    language: str | None = None


class TranscriptionResult(BaseModel):
    text: str
    segments: list[TranscriptionSegment] = Field(default_factory=list)
    language_detected: str | None = None
    duration_sec: float | None = None
    processing_sec: float | None = None


class JobStatusResponse(BaseModel):
    success: bool
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"]
    engine: str | None = None
    language_requested: str | None = None
    language_detected: str | None = None
    text: str | None = None
    segments: list[TranscriptionSegment] | None = None
    duration_sec: float | None = None
    processing_sec: float | None = None
    elapsed_sec: float | None = None
    error_code: str | None = None
    message: str | None = None


class ApiError(BaseModel):
    success: bool = False
    error_code: str
    message: str


class HealthResponse(BaseModel):
    status: str = "ok"
    mode: str = "worker"
    offline: bool
    device: str
    opencc_available: bool


class CapabilitiesResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    default_engine: str | None = None
    languages: list[LanguageEntry]
    engines: list[EngineCapability]
    opencc_available: bool
    max_upload_mb: int
