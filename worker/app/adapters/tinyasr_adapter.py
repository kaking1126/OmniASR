from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from app.adapters.base import BaseASREngine, StreamEvent, StreamSession
from app.audio import TARGET_SAMPLE_RATE, pcm_s16le_bytes_to_float32
from app.registry import EngineUnavailableError, UnsupportedLanguageError
from app.schemas import (
    EngineCapability,
    EngineConfig,
    TranscriptionResult,
    TranscriptionSegment,
)

DEFAULT_LANGUAGES = ["auto", "zh", "yue", "en"]
TINYASR_PACK_MAP: dict[str, str] = {
    "zh": "zh.tzf.gz",
    "yue": "yue.tzf.gz",
    "en": "en-es-it-pt.tzf.gz",
}
WIN32_UNAVAILABLE_REASON = (
    "tinyasr PyPI wheels are only published for Linux x86-64 / macOS arm64; "
    "use TinyASR WASM in browser or run worker on Linux/Docker"
)


class _TinyAsrStreamSession(StreamSession):
    def __init__(
        self,
        adapter: TinyAsrPythonAdapter,
        language: str,
        itn: bool,
    ) -> None:
        self._adapter = adapter
        self._language = language
        self._itn = itn
        self._chunks: list[np.ndarray] = []
        self._closed = False
        self._last_text = ""

    async def push_audio(self, pcm_s16le: bytes) -> list[StreamEvent]:
        if self._closed or not pcm_s16le:
            return []
        samples = pcm_s16le_bytes_to_float32(pcm_s16le)
        if samples.size == 0:
            return []
        self._chunks.append(samples)
        audio = np.concatenate(self._chunks).astype(np.float32)
        res = await asyncio.to_thread(
            self._adapter.transcribe_file, audio, self._language, self._itn
        )
        text = res.text.strip()
        if not text or text == self._last_text:
            return []
        self._last_text = text
        return [
            StreamEvent(
                type="partial",
                text=text,
                language=res.language_detected,
                start=0.0,
                end=round(float(audio.size) / TARGET_SAMPLE_RATE, 3),
            )
        ]

    async def finish(self) -> list[StreamEvent]:
        if self._closed or not self._chunks:
            return []
        audio = np.concatenate(self._chunks).astype(np.float32)
        self._chunks.clear()
        res = await asyncio.to_thread(
            self._adapter.transcribe_file, audio, self._language, self._itn
        )
        text = res.text.strip()
        self._last_text = ""
        if not text:
            return []
        return [
            StreamEvent(
                type="final",
                text=text,
                language=res.language_detected,
                start=0.0,
                end=round(float(audio.size) / TARGET_SAMPLE_RATE, 3),
            )
        ]

    async def close(self) -> None:
        self._closed = True
        self._chunks.clear()


class TinyAsrPythonAdapter(BaseASREngine):
    def __init__(
        self,
        config: EngineConfig,
        model_loader: Callable[[EngineConfig], Any] | None = None,
    ) -> None:
        super().__init__(config)
        self.heavy = False
        self._model_loader = model_loader
        self._model_handle: Any = None
        self._models_by_lang: dict[str, Any] = {}

    def _languages(self) -> list[str]:
        return (
            list(self.config.languages)
            if self.config.languages
            else list(DEFAULT_LANGUAGES)
        )

    def resolve_pack_path(self, language: str) -> Path:
        base_dir = Path(self.config.model_dir or "./models/tinyasr")
        if language == "auto":
            default_lang = str(self.config.options.get("default_lang", "zh"))
            pack_name = TINYASR_PACK_MAP.get(default_lang, TINYASR_PACK_MAP["zh"])
            return base_dir / pack_name
        pack_name = TINYASR_PACK_MAP.get(language)
        if not pack_name:
            raise UnsupportedLanguageError(
                f"TinyASR does not have a configured pack mapping for language '{language}'."
            )
        return base_dir / pack_name

    def _is_available(self) -> tuple[bool, str | None]:
        if self._model_loader is not None:
            return True, None
        if importlib.util.find_spec("tinyasr") is None:
            if sys.platform == "win32":
                return False, WIN32_UNAVAILABLE_REASON
            return (
                False,
                "tinyasr package is not installed; install worker/requirements-tinyasr.txt",
            )
        return True, None

    def describe(self) -> EngineCapability:
        available, reason = self._is_available()
        return EngineCapability(
            id=self.config.id,
            name=self.config.name,
            family=self.config.family,
            status="ready" if available else "unavailable",
            available=available,
            reason=reason,
            supports_file=True,
            supports_realtime=True,
            realtime_mode="native-streaming",
            languages=self._languages(),
            loaded=self.loaded,
            heavy=False,
        )

    def load(self) -> None:
        if self.loaded:
            return
        if self._model_loader is not None:
            self._model_handle = self._model_loader(self.config)
            self.loaded = True
            return
        available, reason = self._is_available()
        if not available:
            raise EngineUnavailableError(reason or "TinyASR unavailable.")
        try:
            import tinyasr
        except ImportError as exc:
            if sys.platform == "win32":
                raise EngineUnavailableError(WIN32_UNAVAILABLE_REASON) from exc
            raise EngineUnavailableError(
                "tinyasr package is not installed; install worker/requirements-tinyasr.txt"
            ) from exc
        self._model_handle = tinyasr
        self.loaded = True

    def unload(self) -> None:
        self._model_handle = None
        self._models_by_lang.clear()
        self.loaded = False

    def _get_lang_model(self, language: str) -> tuple[Any, str]:
        target_lang = (
            str(self.config.options.get("default_lang", "zh"))
            if language == "auto"
            else language
        )
        if self._model_loader is not None and not hasattr(self._model_handle, "load"):
            return self._model_handle, target_lang
        if target_lang in self._models_by_lang:
            return self._models_by_lang[target_lang], target_lang
        pack_path = self.resolve_pack_path(target_lang)
        if not pack_path.is_file():
            raise EngineUnavailableError(
                f"TinyASR model pack not found: {pack_path}"
            )
        if hasattr(self._model_handle, "TinyASR"):
            instance = self._model_handle.TinyASR(str(pack_path))
        elif hasattr(self._model_handle, "load"):
            instance = self._model_handle.load(str(pack_path))
        else:
            raise EngineUnavailableError("Unsupported tinyasr module API.")
        self._models_by_lang[target_lang] = instance
        return instance, target_lang

    def transcribe_file(
        self,
        audio_f32: np.ndarray,
        language: str,
        itn: bool,
    ) -> TranscriptionResult:
        if not self.loaded:
            self.load()
        arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return TranscriptionResult(
                text="",
                segments=[],
                language_detected=None if language == "auto" else language,
                duration_sec=0.0,
                processing_sec=0.0,
            )

        model, resolved_lang = self._get_lang_model(language)
        t0 = time.perf_counter()
        raw_out = model.transcribe(arr)
        processing_sec = round(time.perf_counter() - t0, 3)
        duration_sec = round(float(arr.size) / TARGET_SAMPLE_RATE, 3)

        if isinstance(raw_out, dict):
            text = str(raw_out.get("text", "") or "").strip()
            detected_lang = str(raw_out.get("language") or resolved_lang)
        else:
            text = str(raw_out or "").strip()
            detected_lang = resolved_lang

        segments = (
            [
                TranscriptionSegment(
                    start=0.0,
                    end=duration_sec,
                    text=text,
                    language=detected_lang,
                )
            ]
            if text
            else []
        )
        return TranscriptionResult(
            text=text,
            segments=segments,
            language_detected=detected_lang,
            duration_sec=duration_sec,
            processing_sec=processing_sec,
        )

    async def create_stream_session(
        self,
        language: str,
        itn: bool,
    ) -> StreamSession:
        if not self.loaded:
            await asyncio.to_thread(self.load)
        return _TinyAsrStreamSession(self, language=language, itn=itn)
