from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from app.adapters.base import BaseASREngine, StreamEvent, StreamSession
from app.jobs import JobStore
from app.registry import (
    EngineBusyError,
    EngineRegistry,
    EngineUnavailableError,
    UnsupportedLanguageError,
    default_adapter_factories,
)
from app.schemas import (
    EngineCapability,
    EngineConfig,
    LanguageEntry,
    TranscriptionResult,
    WorkerSettings,
)


class FakeStreamSession(StreamSession):
    async def push_audio(self, pcm_s16le: bytes) -> list[StreamEvent]:
        return [StreamEvent(type="partial", text="hi")]

    async def finish(self) -> list[StreamEvent]:
        return [StreamEvent(type="final", text="hi there")]

    async def close(self) -> None:
        return None


class FakeEngine(BaseASREngine):
    def __init__(self, config: EngineConfig) -> None:
        super().__init__(config)
        self.load_calls = 0
        self.unload_calls = 0

    def describe(self) -> EngineCapability:
        return EngineCapability(
            id=self.config.id,
            name=self.config.name,
            family=self.config.family,
            status="loaded" if self.loaded else "ready",
            available=True,
            supports_file=True,
            supports_realtime=True,
            realtime_mode="native-streaming",
            languages=list(self.config.languages),
            loaded=self.loaded,
            heavy=self.heavy,
        )

    def load(self) -> None:
        self.load_calls += 1
        self.loaded = True

    def unload(self) -> None:
        self.unload_calls += 1
        self.loaded = False

    def transcribe_file(
        self, audio_f32: np.ndarray, language: str, itn: bool
    ) -> TranscriptionResult:
        return TranscriptionResult(text="ok", language_detected=language)

    async def create_stream_session(self, language: str, itn: bool) -> StreamSession:
        return FakeStreamSession()


def _make_settings(**overrides) -> WorkerSettings:
    defaults = dict(
        languages_path=Path("config/languages.json"),
        engines_path=Path("config/engines.example.yaml"),
        max_loaded_heavy_models=1,
        max_concurrent_ws=1,
    )
    defaults.update(overrides)
    return WorkerSettings(**defaults)


def _make_langs() -> list[LanguageEntry]:
    return [
        LanguageEntry(code="auto", label="Auto", nativeLabel="Auto", enabled=True),
        LanguageEntry(code="zh", label="Mandarin", nativeLabel="普通话", enabled=True, aliases=["cmn"]),
        LanguageEntry(code="yue", label="Cantonese", nativeLabel="廣東話", enabled=True, aliases=["zh-HK"]),
        LanguageEntry(code="en", label="English", nativeLabel="English", enabled=True),
        LanguageEntry(code="ja", label="Japanese", nativeLabel="日本語", enabled=False),
    ]


def _make_cfg(engine_id: str, heavy: bool = True, languages=None) -> EngineConfig:
    return EngineConfig(
        id=engine_id,
        type="fake",
        name=engine_id,
        family="test",
        enabled=True,
        heavy=heavy,
        languages=languages or ["auto", "zh", "yue", "en"],
    )


def test_missing_optional_dependency_marks_engine_unavailable_without_crashing() -> None:
    def _failing_factory(cfg: EngineConfig) -> BaseASREngine:
        raise ImportError("funasr not installed")

    registry = EngineRegistry(
        settings=_make_settings(),
        languages=_make_langs(),
        configs=[_make_cfg("missing-eng")],
        adapter_factories={"fake": _failing_factory},
    )
    caps = registry.list_capabilities()
    assert len(caps) == 1
    assert caps[0].available is False
    assert caps[0].status == "unavailable"
    assert "funasr not installed" in (caps[0].reason or "")

    async def _run() -> None:
        with pytest.raises(EngineUnavailableError):
            async with registry.acquire_engine_lock("missing-eng"):
                pass

    asyncio.run(_run())


def test_default_adapter_factories_cover_all_six_types_gracefully() -> None:
    factories = default_adapter_factories()
    expected = {
        "funasr-sensevoice",
        "funasr-paraformer-native",
        "funasr-paraformer-ws",
        "faster-whisper",
        "tinyasr-python",
        "openai-compat",
    }
    assert expected.issubset(set(factories.keys()))
    for engine_type in expected:
        eng = factories[engine_type](
            EngineConfig(
                id=engine_type,
                type=engine_type,
                name=engine_type,
                family="test",
                enabled=True,
                heavy=False,
                languages=["zh"],
            )
        )
        cap = eng.describe()
        assert cap.id == engine_type
        assert isinstance(cap.available, bool)


def test_heavy_model_eviction_unloads_previous_idle_engine_when_cap_is_one() -> None:
    registry = EngineRegistry(
        settings=_make_settings(max_loaded_heavy_models=1),
        languages=_make_langs(),
        configs=[_make_cfg("a", heavy=True), _make_cfg("b", heavy=True)],
        adapter_factories={"fake": FakeEngine},
    )
    eng_a = registry.get_engine("a")
    eng_b = registry.get_engine("b")

    async def _run() -> None:
        async with registry.acquire_engine_lock("a"):
            assert eng_a.loaded is True
        async with registry.acquire_engine_lock("b"):
            assert eng_b.loaded is True
            assert eng_a.loaded is False
            assert eng_a.unload_calls == 1

    asyncio.run(_run())


def test_heavy_model_eviction_does_not_unload_engine_actively_in_use() -> None:
    registry = EngineRegistry(
        settings=_make_settings(max_loaded_heavy_models=1),
        languages=_make_langs(),
        configs=[_make_cfg("a", heavy=True), _make_cfg("b", heavy=True)],
        adapter_factories={"fake": FakeEngine},
    )
    eng_a = registry.get_engine("a")
    eng_b = registry.get_engine("b")

    async def _run() -> None:
        async with registry.acquire_engine_lock("a"):
            with pytest.raises(EngineBusyError) as exc:
                async with registry.acquire_engine_lock("b"):
                    pass
            assert exc.value.error_code == "BUSY"
            assert eng_a.unload_calls == 0
            assert eng_a.loaded is True
            assert eng_b.loaded is False

    asyncio.run(_run())


def test_ws_slot_limit_raises_busy_and_releases_on_exit() -> None:
    registry = EngineRegistry(
        settings=_make_settings(max_concurrent_ws=1),
        languages=_make_langs(),
        configs=[],
        adapter_factories={},
    )

    async def _run() -> None:
        async with registry.acquire_ws_slot():
            with pytest.raises(EngineBusyError) as exc:
                async with registry.acquire_ws_slot():
                    pass
            assert exc.value.error_code == "BUSY"
        async with registry.acquire_ws_slot():
            pass

    asyncio.run(_run())


def test_job_store_lifecycle_and_ttl_expiry() -> None:
    now = 100.0
    store = JobStore(ttl_sec=900, clock=lambda: now)
    job_id = store.create_job(engine="a", language_requested="yue")
    queued = store.get_job(job_id)
    assert queued is not None and queued.status == "queued"

    now += 1.5
    store.set_processing(job_id)
    processing = store.get_job(job_id)
    assert processing is not None and processing.status == "processing"
    assert processing.elapsed_sec == pytest.approx(1.5)

    now += 2.0
    store.set_completed(
        job_id,
        TranscriptionResult(
            text="你好",
            language_detected="yue",
            duration_sec=1.2,
            processing_sec=0.4,
        ),
    )
    done = store.get_job(job_id)
    assert done is not None and done.status == "completed"
    assert done.text == "你好"
    assert done.language_detected == "yue"

    now += 901.0
    assert store.get_job(job_id) is None


def test_validate_language_resolves_alias_and_rejects_unsupported() -> None:
    registry = EngineRegistry(
        settings=_make_settings(),
        languages=_make_langs(),
        configs=[
            _make_cfg("multi", languages=["auto", "zh", "yue", "en"]),
            _make_cfg("zh_only", languages=["zh"]),
        ],
        adapter_factories={"fake": FakeEngine},
    )
    assert registry.validate_language(registry.get_engine("multi"), "zh-HK") == "yue"
    assert registry.validate_language(registry.get_engine("zh_only"), "cmn") == "zh"

    with pytest.raises(UnsupportedLanguageError):
        registry.validate_language(registry.get_engine("zh_only"), "yue")
    with pytest.raises(UnsupportedLanguageError):
        registry.validate_language(registry.get_engine("multi"), "ja")
    with pytest.raises(UnsupportedLanguageError):
        registry.validate_language(registry.get_engine("multi"), "xx")
