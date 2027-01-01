from __future__ import annotations

import asyncio
import gc
import importlib
import sys
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable

import numpy as np

from app.adapters.base import BaseASREngine, StreamSession
from app.config import resolve_language_code
from app.schemas import (
    EngineCapability,
    EngineConfig,
    LanguageEntry,
    TranscriptionResult,
    WorkerSettings,
)


class EngineBusyError(Exception):
    error_code = "BUSY"


class EngineUnavailableError(Exception):
    error_code = "ENGINE_UNAVAILABLE"


class EngineNotFoundError(Exception):
    error_code = "ENGINE_NOT_FOUND"


class UnsupportedLanguageError(Exception):
    error_code = "UNSUPPORTED_LANGUAGE"


class _UnavailableEngine(BaseASREngine):
    def __init__(self, config: EngineConfig, reason: str) -> None:
        super().__init__(config)
        self._reason = reason

    def describe(self) -> EngineCapability:
        return EngineCapability(
            id=self.config.id,
            name=self.config.name,
            family=self.config.family,
            status="unavailable",
            available=False,
            reason=self._reason,
            supports_file=False,
            supports_realtime=False,
            realtime_mode="none",
            languages=list(self.config.languages),
            loaded=False,
            heavy=self.heavy,
        )

    def load(self) -> None:
        raise EngineUnavailableError(self._reason)

    def unload(self) -> None:
        self.loaded = False

    def transcribe_file(
        self,
        audio_f32: np.ndarray,
        language: str,
        itn: bool,
    ) -> TranscriptionResult:
        raise EngineUnavailableError(self._reason)

    async def create_stream_session(self, language: str, itn: bool) -> StreamSession:
        raise EngineUnavailableError(self._reason)


ADAPTER_SPECS: dict[str, tuple[str, str]] = {
    "funasr-sensevoice": (
        "app.adapters.funasr_sensevoice",
        "FunAsrSenseVoiceAdapter",
    ),
    "funasr-paraformer-native": (
        "app.adapters.funasr_paraformer_native",
        "FunAsrParaformerNativeAdapter",
    ),
    "funasr-paraformer-ws": (
        "app.adapters.funasr_paraformer_ws",
        "FunAsrParaformerWsAdapter",
    ),
    "faster-whisper": (
        "app.adapters.faster_whisper_adapter",
        "FasterWhisperAdapter",
    ),
    "tinyasr-python": (
        "app.adapters.tinyasr_adapter",
        "TinyAsrPythonAdapter",
    ),
    "openai-compat": (
        "app.adapters.openai_compat_adapter",
        "OpenAiCompatAdapter",
    ),
}


def _make_lazy_factory(
    module_path: str,
    class_name: str,
) -> Callable[[EngineConfig], BaseASREngine]:
    def _factory(config: EngineConfig) -> BaseASREngine:
        try:
            module = importlib.import_module(module_path)
            adapter_cls = getattr(module, class_name)
        except (ImportError, AttributeError) as exc:
            return _UnavailableEngine(
                config,
                reason=f"Adapter unavailable ({module_path}.{class_name}): {exc}",
            )
        return adapter_cls(config)

    return _factory


def default_adapter_factories() -> dict[str, Callable[[EngineConfig], BaseASREngine]]:
    return {
        engine_type: _make_lazy_factory(module_path, class_name)
        for engine_type, (module_path, class_name) in ADAPTER_SPECS.items()
    }


def _release_memory() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)):
            try:
                if cuda.is_available():
                    cuda.empty_cache()
            except Exception:
                pass


class EngineRegistry:
    def __init__(
        self,
        settings: WorkerSettings,
        languages: list[LanguageEntry],
        configs: list[EngineConfig],
        adapter_factories: dict[str, Callable[[EngineConfig], BaseASREngine]] | None = None,
    ) -> None:
        self.settings = settings
        self.languages = languages
        self._lang_by_code = {entry.code: entry for entry in languages}
        factories = (
            adapter_factories
            if adapter_factories is not None
            else default_adapter_factories()
        )
        self._engines: dict[str, BaseASREngine] = {}
        self._engine_locks: dict[str, asyncio.Lock] = {}
        self._in_flight: dict[str, int] = {}
        self._heavy_lru: OrderedDict[str, BaseASREngine] = OrderedDict()
        self._coord_lock = asyncio.Lock()
        self._active_ws = 0

        for cfg in configs:
            if not cfg.enabled:
                continue
            factory = factories.get(cfg.type)
            if factory is None:
                engine: BaseASREngine = _UnavailableEngine(
                    cfg, reason=f"No adapter registered for engine type '{cfg.type}'."
                )
            else:
                try:
                    engine = factory(cfg)
                except Exception as exc:
                    engine = _UnavailableEngine(cfg, reason=str(exc))
            self._engines[cfg.id] = engine
            self._engine_locks[cfg.id] = asyncio.Lock()
            self._in_flight[cfg.id] = 0

    def list_capabilities(self) -> list[EngineCapability]:
        return [engine.describe() for engine in self._engines.values()]

    def get_engine(self, engine_id: str) -> BaseASREngine:
        engine = self._engines.get(engine_id)
        if engine is None:
            raise EngineNotFoundError(f"Unknown engine '{engine_id}'.")
        return engine

    def validate_language(self, engine: BaseASREngine, requested: str) -> str:
        canonical = resolve_language_code(requested, self.languages)
        if canonical is None:
            raise UnsupportedLanguageError(
                f"Language '{requested}' is not registered in languages.json."
            )
        entry = self._lang_by_code.get(canonical)
        if entry is None or not entry.enabled:
            raise UnsupportedLanguageError(
                f"Language '{canonical}' is disabled in languages.json."
            )
        supported = set(engine.describe().languages)
        if canonical not in supported:
            raise UnsupportedLanguageError(
                f"Engine '{engine.config.id}' does not support language '{canonical}'. "
                f"Supported: {sorted(supported)}"
            )
        return canonical

    @asynccontextmanager
    async def acquire_engine_lock(self, engine_id: str) -> AsyncIterator[BaseASREngine]:
        engine = self.get_engine(engine_id)
        capability = engine.describe()
        if not capability.available:
            raise EngineUnavailableError(
                capability.reason or f"Engine '{engine_id}' is unavailable."
            )

        max_heavy = max(1, int(self.settings.max_loaded_heavy_models))
        evicted_any = False
        async with self._coord_lock:
            if engine.heavy and engine_id not in self._heavy_lru:
                while len(self._heavy_lru) >= max_heavy:
                    candidate_id = next(
                        (
                            cid
                            for cid in self._heavy_lru
                            if self._in_flight.get(cid, 0) == 0
                        ),
                        None,
                    )
                    if candidate_id is None:
                        raise EngineBusyError(
                            "All heavy model slots are currently in use; retry shortly."
                        )
                    candidate = self._heavy_lru.pop(candidate_id)
                    try:
                        await asyncio.to_thread(candidate.unload)
                    finally:
                        candidate.loaded = False
                    evicted_any = True
                self._heavy_lru[engine_id] = engine
            elif engine.heavy:
                self._heavy_lru.move_to_end(engine_id)

            self._in_flight[engine_id] = self._in_flight.get(engine_id, 0) + 1

        if evicted_any:
            _release_memory()

        lock = self._engine_locks[engine_id]
        try:
            async with lock:
                if not engine.loaded:
                    try:
                        await asyncio.to_thread(engine.load)
                        engine.loaded = True
                    except Exception:
                        async with self._coord_lock:
                            if engine.heavy and not engine.loaded:
                                self._heavy_lru.pop(engine_id, None)
                        raise
                yield engine
        finally:
            async with self._coord_lock:
                self._in_flight[engine_id] = max(
                    0, self._in_flight.get(engine_id, 1) - 1
                )
                if engine.heavy and engine.loaded and engine_id in self._heavy_lru:
                    self._heavy_lru.move_to_end(engine_id)

    @asynccontextmanager
    async def acquire_ws_slot(self) -> AsyncIterator[None]:
        max_ws = max(1, int(self.settings.max_concurrent_ws))
        if self._active_ws >= max_ws:
            raise EngineBusyError(
                f"Maximum concurrent WebSocket sessions ({max_ws}) reached. "
                "Stop the active session or wait for model download/loading to finish."
            )
        self._active_ws += 1
        try:
            yield
        finally:
            self._active_ws = max(0, self._active_ws - 1)
