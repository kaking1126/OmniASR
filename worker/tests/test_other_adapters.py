from __future__ import annotations

import io
import json
import sys
import wave
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from app.adapters.faster_whisper_adapter import (
    FasterWhisperAdapter,
    whisper_supports_cantonese,
)
from app.adapters.funasr_paraformer_native import FunAsrParaformerNativeAdapter
from app.adapters.funasr_paraformer_ws import FunAsrParaformerWsAdapter
from app.adapters.funasr_sensevoice import FunAsrSenseVoiceAdapter
from app.adapters.openai_compat_adapter import OpenAiCompatAdapter
from app.adapters.tinyasr_adapter import TinyAsrPythonAdapter
from app.audio import float32_to_pcm_s16le_bytes
from app.registry import _UnavailableEngine, default_adapter_factories
from app.schemas import EngineConfig


def _tone_pcm(duration_sec: float, amplitude: float = 0.25, sr: int = 16000) -> bytes:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    samples = (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    return float32_to_pcm_s16le_bytes(samples)


def _silence_pcm(duration_sec: float, sr: int = 16000) -> bytes:
    return float32_to_pcm_s16le_bytes(np.zeros(int(duration_sec * sr), dtype=np.float32))


def test_faster_whisper_capability_enforces_yue_only_on_large_v3():
    assert whisper_supports_cantonese("small") is False
    assert whisper_supports_cantonese("medium") is False
    assert whisper_supports_cantonese("large-v3") is True
    assert whisper_supports_cantonese("large-v3-turbo") is True

    small_cfg = EngineConfig(
        id="fw-small",
        type="faster-whisper",
        name="Faster-Whisper Small",
        family="whisper",
        model_size="small",
        languages=["auto", "zh", "yue", "en"],
    )
    turbo_cfg = EngineConfig(
        id="fw-turbo",
        type="faster-whisper",
        name="Faster-Whisper Turbo",
        family="whisper",
        model_size="large-v3-turbo",
        languages=["auto", "zh", "yue", "en"],
    )
    small_adapter = FasterWhisperAdapter(small_cfg, model_loader=lambda _c: object())
    turbo_adapter = FasterWhisperAdapter(turbo_cfg, model_loader=lambda _c: object())
    assert "yue" not in small_adapter.describe().languages
    assert small_adapter.describe().languages == ["auto", "zh", "en"]
    assert "yue" in turbo_adapter.describe().languages
    assert turbo_adapter.describe().realtime_mode == "vad-chunked"


@pytest.mark.asyncio
async def test_faster_whisper_stream_sets_condition_on_previous_text_false():
    calls: list[dict] = []

    class FakeWhisperModel:
        def transcribe(self, audio, **kwargs):
            calls.append(dict(kwargs))
            segs = [SimpleNamespace(start=0.0, end=0.5, text=" hello world")]
            info = SimpleNamespace(language="en")
            return iter(segs), info

    cfg = EngineConfig(
        id="faster-whisper",
        type="faster-whisper",
        name="Faster-Whisper",
        family="whisper",
        model_size="large-v3-turbo",
        languages=["auto", "zh", "yue", "en"],
        options={"partial_interval_sec": 0.4, "silence_end_sec": 0.4, "vad_rms_threshold": 0.01},
    )
    adapter = FasterWhisperAdapter(cfg, model_loader=lambda _c: FakeWhisperModel())
    adapter.load()

    res = adapter.transcribe_file(np.full(8000, 0.2, dtype=np.float32), "auto", True)
    assert res.text == "hello world"
    assert res.language_detected == "en"
    assert calls[0]["language"] is None
    assert calls[0]["vad_filter"] is True

    calls.clear()
    session = await adapter.create_stream_session("auto", True)
    try:
        partial = await session.push_audio(_tone_pcm(0.5))
        assert any(e.type == "partial" and e.text == "hello world" for e in partial)
        finals = await session.push_audio(_silence_pcm(0.5))
        assert any(e.type == "final" and e.text == "hello world" for e in finals)
    finally:
        await session.close()

    assert len(calls) >= 2
    for call in calls:
        assert call["condition_on_previous_text"] is False
        assert call["vad_filter"] is True
        assert call["language"] is None


def test_tinyasr_python_reports_unavailable_on_win32_without_wheel(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    cfg = EngineConfig(
        id="tinyasr-python",
        type="tinyasr-python",
        name="TinyASR (Python Native)",
        family="tinyasr",
        heavy=True,  # adapter must enforce heavy=False
        model_dir="./models/tinyasr",
        languages=["auto", "zh", "yue", "en"],
    )
    adapter = TinyAsrPythonAdapter(cfg)
    cap = adapter.describe()
    assert cap.available is False
    assert cap.heavy is False
    assert adapter.heavy is False
    assert cap.realtime_mode == "native-streaming"
    assert (
        cap.reason
        == "tinyasr PyPI wheels are only published for Linux x86-64 / macOS arm64; use TinyASR WASM in browser or run worker on Linux/Docker"
    )
    assert adapter.resolve_pack_path("zh").name == "zh.tzf.gz"
    assert adapter.resolve_pack_path("yue").name == "yue.tzf.gz"
    assert adapter.resolve_pack_path("en").name == "en-es-it-pt.tzf.gz"


@pytest.mark.asyncio
async def test_openai_compat_adapter_posts_multipart_wav_and_parses_text(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_COMPAT_KEY", "secret-token")
    captured: dict = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["content_type"] = request.headers.get("content-type", "")
        body = request.read()
        captured["body"] = body
        return httpx.Response(200, json={"text": "你好 open ai", "language": "zh"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        cfg = EngineConfig(
            id="openai-compat",
            type="openai-compat",
            name="Custom OpenAI-Compat",
            family="custom",
            heavy=True,  # adapter must enforce heavy=False
            base_url="http://localhost:8001",
            api_key_env="TEST_OPENAI_COMPAT_KEY",
            model="whisper-1",
            languages=["auto", "zh", "yue", "en"],
            options={"partial_interval_sec": 0.4, "silence_end_sec": 0.4, "vad_rms_threshold": 0.01},
        )
        adapter = OpenAiCompatAdapter(cfg, http_client=client)
        cap = adapter.describe()
        assert cap.available is True
        assert cap.heavy is False
        assert adapter.heavy is False
        assert cap.realtime_mode == "vad-chunked"

        audio = np.full(16000, 0.2, dtype=np.float32)
        res = adapter.transcribe_file(audio, language="zh", itn=True)
        assert res.text == "你好 open ai"
        assert res.language_detected == "zh"
        assert captured["url"] == "http://localhost:8001/v1/audio/transcriptions"
        assert captured["auth"] == "Bearer secret-token"
        assert "multipart/form-data" in captured["content_type"]
        assert b"RIFF" in captured["body"]
        assert b"WAVE" in captured["body"]

        # Verify WAV helper produces valid 16kHz mono 16-bit WAV
        wav_bytes = adapter._encode_wav_bytes(audio)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000

        # Calling sync transcribe_file inside running asyncio event loop also works
        res_in_loop = adapter.transcribe_file(audio, language="auto", itn=True)
        assert res_in_loop.text == "你好 open ai"

        # Streaming emits partial and final via AsyncClient
        session = await adapter.create_stream_session("zh", True)
        try:
            partials = await session.push_audio(_tone_pcm(0.5))
            assert any(e.type == "partial" and e.text == "你好 open ai" for e in partials)
            finals = await session.finish()
            assert any(e.type == "final" and e.text == "你好 open ai" for e in finals)
        finally:
            await session.close()
    finally:
        await client.aclose()


def test_default_adapter_factories_cover_all_six_engine_types():
    factories = default_adapter_factories()
    expected = {
        "funasr-sensevoice": FunAsrSenseVoiceAdapter,
        "funasr-paraformer-native": FunAsrParaformerNativeAdapter,
        "funasr-paraformer-ws": FunAsrParaformerWsAdapter,
        "faster-whisper": FasterWhisperAdapter,
        "tinyasr-python": TinyAsrPythonAdapter,
        "openai-compat": OpenAiCompatAdapter,
    }
    assert set(factories.keys()) == set(expected.keys())
    for engine_type, expected_cls in expected.items():
        cfg = EngineConfig(
            id=engine_type,
            type=engine_type,
            name=engine_type,
            family="test",
            ws_url="ws://localhost:10095" if engine_type == "funasr-paraformer-ws" else None,
            base_url="http://localhost:8001" if engine_type == "openai-compat" else None,
        )
        instance = factories[engine_type](cfg)
        assert not isinstance(instance, _UnavailableEngine)
        assert isinstance(instance, expected_cls)
