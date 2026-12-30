from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
from pydantic import BaseModel

from app.schemas import EngineCapability, EngineConfig, TranscriptionResult


class StreamEvent(BaseModel):
    type: Literal["partial", "final", "error", "done"]
    text: str = ""
    language: str | None = None
    start: float | None = None
    end: float | None = None
    error_code: str | None = None
    message: str | None = None


class StreamSession(ABC):
    @abstractmethod
    async def push_audio(self, pcm_s16le: bytes) -> list[StreamEvent]:
        raise NotImplementedError

    @abstractmethod
    async def finish(self) -> list[StreamEvent]:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class BaseASREngine(ABC):
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.heavy: bool = bool(config.heavy)
        self.loaded: bool = False

    @abstractmethod
    def describe(self) -> EngineCapability:
        raise NotImplementedError

    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def unload(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def transcribe_file(
        self,
        audio_f32: np.ndarray,
        language: str,
        itn: bool,
    ) -> TranscriptionResult:
        raise NotImplementedError

    @abstractmethod
    async def create_stream_session(
        self,
        language: str,
        itn: bool,
    ) -> StreamSession:
        raise NotImplementedError
