from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from app.adapters.funasr_paraformer_native import FunAsrParaformerNativeAdapter
from app.adapters.funasr_paraformer_ws import FunAsrParaformerWsAdapter
from app.adapters.funasr_sensevoice import (
    FunAsrSenseVoiceAdapter,
    strip_sensevoice_tags,
)
from app.audio import float32_to_pcm_s16le_bytes
from app.registry import EngineUnavailableError
from app.schemas import EngineConfig


def _tone_pcm(duration_sec: float, amplitude: float = 0.25, sr: int = 16000) -> bytes:
    n = int(duration_sec * sr)
    t = np.arange(n, dtype=np.float32) / sr
    samples = (amplitude * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    return float32_to_pcm_s16le_bytes(samples)


def _silence_pcm(duration_sec: float, sr: int = 16000) -> bytes:
    return float32_to_pcm_s16le_bytes(np.zeros(int(duration_sec * sr), dtype=np.float32))


def test_strip_sensevoice_tags_extracts_yue_and_cleans_text():
    clean, lang = strip_sensevoice_tags(
        "<|yue|><|NEUTRAL|><|Speech|><|withitn|>你好，今日天氣好好。"
    )
    assert clean == "你好，今日天氣好好。"
    assert lang == "yue"

    clean_zh, lang_zh = strip_sensevoice_tags("<|zh|><|HAPPY|><|woitn|>今天天气不错")
    assert clean_zh == "今天天气不错"
    assert lang_zh == "zh"

    clean_en, lang_en = strip_sensevoice_tags("<|en|><|Speech|> Hello world ")
    assert clean_en == "Hello world"
    assert lang_en == "en"

    clean_none, lang_none = strip_sensevoice_tags("<|nospeech|><|BGM|>")
    assert clean_none == ""
    assert lang_none is None


def test_sensevoice_missing_funasr_reports_unavailable(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    cfg = EngineConfig(
        id="funasr-sensevoice",
        type="funasr-sensevoice",
        name="FunASR SenseVoiceSmall",
        family="funasr",
        heavy=True,
        model="iic/SenseVoiceSmall",
    )
    adapter = FunAsrSenseVoiceAdapter(cfg)
    cap = adapter.describe()
    assert cap.available is False
    assert cap.status == "unavailable"
    assert cap.realtime_mode == "vad-chunked"
    assert cap.languages == ["auto", "zh", "yue", "en"]
    assert cap.reason and "funasr" in cap.reason.lower()


@pytest.mark.asyncio
async def test_sensevoice_file_and_vad_chunked_streaming_with_fake_model():
    calls: list[dict] = []

    class FakeSenseVoiceModel:
        def generate(self, **kwargs):
            calls.append(kwargs)
            return [{"text": "<|yue|><|NEUTRAL|><|Speech|><|withitn|>你好世界"}]

    cfg = EngineConfig(
        id="funasr-sensevoice",
        type="funasr-sensevoice",
        name="FunASR SenseVoiceSmall",
        family="funasr",
        heavy=True,
        model="iic/SenseVoiceSmall",
        options={"partial_interval_sec": 0.4, "silence_end_sec": 0.4, "vad_rms_threshold": 0.01},
    )
    adapter = FunAsrSenseVoiceAdapter(cfg, model_loader=lambda _cfg: FakeSenseVoiceModel())
    cap = adapter.describe()
    assert cap.available is True
    assert cap.realtime_mode == "vad-chunked"
    assert cap.languages == ["auto", "zh", "yue", "en"]

    adapter.load()
    assert adapter.loaded is True

    audio = np.full(16000, 0.2, dtype=np.float32)
    result = adapter.transcribe_file(audio, language="auto", itn=True)
    assert result.text == "你好世界"
    assert result.language_detected == "yue"
    assert result.duration_sec == pytest.approx(1.0, abs=0.01)
    assert len(result.segments) == 1
    assert result.segments[0].language == "yue"
    assert calls[0]["language"] == "auto"
    assert calls[0]["use_itn"] is True

    session = await adapter.create_stream_session("auto", True)
    try:
        partial_events = await session.push_audio(_tone_pcm(0.5))
        assert any(e.type == "partial" and e.text == "你好世界" and e.language == "yue" for e in partial_events)

        silence_events = await session.push_audio(_silence_pcm(0.5))
        assert any(e.type == "final" and e.text == "你好世界" and e.language == "yue" for e in silence_events)

        # Active speech flushed on finish()
        await session.push_audio(_tone_pcm(0.2))
        finish_events = await session.finish()
        assert any(e.type == "final" and e.text == "你好世界" for e in finish_events)
    finally:
        await session.close()

    adapter.unload()
    assert adapter.loaded is False


@pytest.mark.asyncio
async def test_paraformer_native_streaming_passes_cache_and_is_final():
    calls: list[dict] = []

    class FakeParaformerModel:
        def generate(self, **kwargs):
            calls.append(dict(kwargs))
            cache = kwargs["cache"]
            step = cache.get("step", 0) + 1
            cache["step"] = step
            if kwargs["is_final"]:
                return [{"text": "世界"}]
            return [{"text": "你好" if step == 1 else "欢迎"}]

    cfg = EngineConfig(
        id="funasr-paraformer-native",
        type="funasr-paraformer-native",
        name="FunASR Paraformer (Native Streaming)",
        family="funasr",
        heavy=True,
        model="paraformer-zh-streaming",
        options={
            "chunk_size": [0, 10, 5],
            "encoder_chunk_look_back": 4,
            "decoder_chunk_look_back": 1,
        },
    )
    adapter = FunAsrParaformerNativeAdapter(
        cfg, model_loader=lambda _cfg: FakeParaformerModel()
    )
    cap = adapter.describe()
    assert cap.available is True
    assert cap.realtime_mode == "native-streaming"
    assert cap.languages == ["zh"]

    adapter.load()
    session = await adapter.create_stream_session("zh", True)
    try:
        # 10 * 960 = 9600 samples = 0.6s per chunk stride
        stride_bytes = _tone_pcm(0.6)
        partial_1 = await session.push_audio(stride_bytes)
        assert len(partial_1) == 1
        assert partial_1[0].type == "partial"
        assert partial_1[0].text == "你好"
        assert calls[0]["is_final"] is False
        assert calls[0]["chunk_size"] == [0, 10, 5]
        assert calls[0]["encoder_chunk_look_back"] == 4
        assert calls[0]["decoder_chunk_look_back"] == 1
        first_cache_ref = calls[0]["cache"]

        partial_2 = await session.push_audio(stride_bytes + _tone_pcm(0.1))
        assert any(e.type == "partial" and "欢迎" in e.text for e in partial_2)
        assert calls[1]["cache"] is first_cache_ref
        assert calls[1]["is_final"] is False

        final_events = await session.finish()
        assert len(final_events) == 1
        assert final_events[0].type == "final"
        assert "你好" in final_events[0].text and "世界" in final_events[0].text
        assert calls[-1]["is_final"] is True
        assert calls[-1]["cache"] is first_cache_ref
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_paraformer_ws_proxy_translates_2pass_events_and_offline_file():
    sent_frames: list[str | bytes] = []

    class FakeWebSocket:
        def __init__(self, incoming: list[str]):
            self._incoming = list(incoming)
            self.closed = False

        async def send(self, data):
            sent_frames.append(data)

        async def recv(self):
            if not self._incoming:
                raise EOFError("closed")
            return self._incoming.pop(0)

        async def close(self):
            self.closed = True

    ws_responses = [
        [
            json.dumps({"mode": "2pass-online", "text": "你"}),
            json.dumps({"mode": "2pass-offline", "text": "你好。", "is_final": True}),
        ],
        [
            json.dumps({"mode": "offline", "text": "离线测试。", "is_final": True}),
        ],
    ]
    connected_urls: list[str] = []

    async def fake_connector(url: str, **_kwargs):
        connected_urls.append(url)
        return FakeWebSocket(ws_responses.pop(0))

    cfg = EngineConfig(
        id="funasr-paraformer-ws",
        type="funasr-paraformer-ws",
        name="FunASR Paraformer (Docker WS Proxy)",
        family="funasr",
        heavy=True,  # adapter must enforce heavy=False
        ws_url="ws://localhost:10095",
        options={"mode": "2pass", "chunk_size": [5, 10, 5], "chunk_interval": 10},
    )
    adapter = FunAsrParaformerWsAdapter(cfg, ws_connector=fake_connector)
    cap = adapter.describe()
    assert cap.available is True
    assert cap.heavy is False
    assert adapter.heavy is False
    assert cap.realtime_mode == "2pass"
    assert cap.languages == ["zh"]

    session = await adapter.create_stream_session("zh", True)
    try:
        events = await session.push_audio(_tone_pcm(0.2))
        events.extend(await session.finish())
    finally:
        await session.close()

    assert connected_urls[0] == "ws://localhost:10095"
    start_payload = json.loads(sent_frames[0])
    assert start_payload["mode"] == "2pass"
    assert start_payload["audio_fs"] == 16000
    assert start_payload["is_speaking"] is True
    assert any(isinstance(f, bytes) for f in sent_frames)
    assert any(json.loads(f).get("is_speaking") is False for f in sent_frames if isinstance(f, str))
    assert any(e.type == "partial" and e.text == "你" for e in events)
    assert any(e.type == "final" and e.text == "你好。" for e in events)

    sent_frames.clear()
    audio = np.full(16000, 0.1, dtype=np.float32)
    result = adapter.transcribe_file(audio, language="zh", itn=True)
    assert result.text == "离线测试。"
    assert result.language_detected == "zh"
    offline_start = json.loads(sent_frames[0])
    assert offline_start["mode"] == "offline"


def test_paraformer_ws_invalid_scheme_reports_unavailable():
    cfg = EngineConfig(
        id="funasr-paraformer-ws",
        type="funasr-paraformer-ws",
        name="FunASR WS",
        family="funasr",
        heavy=False,
        ws_url="http://localhost:10095",
    )
    adapter = FunAsrParaformerWsAdapter(cfg)
    cap = adapter.describe()
    assert cap.available is False
    assert cap.status == "unavailable"
    assert cap.reason and "ws://" in cap.reason


@pytest.mark.asyncio
async def test_paraformer_ws_unreachable_reports_clean_error():
    async def failing_connector(url: str, **_kwargs):
        raise ConnectionRefusedError(f"Connection refused: {url}")

    cfg = EngineConfig(
        id="funasr-paraformer-ws",
        type="funasr-paraformer-ws",
        name="FunASR WS",
        family="funasr",
        heavy=False,
        ws_url="ws://127.0.0.1:19999",
    )
    adapter = FunAsrParaformerWsAdapter(cfg, ws_connector=failing_connector)

    session = await adapter.create_stream_session("zh", True)
    try:
        events = await session.push_audio(_tone_pcm(0.1))
        assert len(events) == 1
        assert events[0].type == "error"
        assert events[0].error_code == "UPSTREAM_UNREACHABLE"
        assert "127.0.0.1:19999" in (events[0].message or "")
    finally:
        await session.close()

    with pytest.raises(EngineUnavailableError):
        adapter.transcribe_file(np.zeros(1600, dtype=np.float32), "zh", True)
