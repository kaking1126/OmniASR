from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.adapters.base import BaseASREngine, StreamEvent, StreamSession
from app.main import create_app
from app.schemas import (
    EngineCapability,
    EngineConfig,
    LanguageEntry,
    TranscriptionResult,
    TranscriptionSegment,
    WorkerSettings,
)


def _make_wav_bytes(duration_sec: float = 0.25, sr: int = 16000) -> bytes:
    samples = np.zeros(int(duration_sec * sr), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class FakeStreamSession(StreamSession):
    def __init__(self, language: str) -> None:
        self.language = language
        self.closed = False

    async def push_audio(self, pcm_s16le: bytes) -> list[StreamEvent]:
        return [StreamEvent(type="partial", text="你好", language=self.language)]

    async def finish(self) -> list[StreamEvent]:
        return [
            StreamEvent(
                type="final",
                text="你好世界",
                language=self.language,
                start=0.0,
                end=0.5,
            )
        ]

    async def close(self) -> None:
        self.closed = True


class FakeEngine(BaseASREngine):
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
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def transcribe_file(
        self, audio_f32: np.ndarray, language: str, itn: bool
    ) -> TranscriptionResult:
        return TranscriptionResult(
            text="你好，今日天氣好好。",
            segments=[
                TranscriptionSegment(
                    start=0.0, end=0.25, text="你好，今日天氣好好。", language="yue"
                )
            ],
            language_detected="yue" if language == "auto" else language,
        )

    async def create_stream_session(self, language: str, itn: bool) -> StreamSession:
        return FakeStreamSession("yue" if language == "auto" else language)


def _build_test_app(**settings_overrides):
    defaults = dict(
        languages_path=Path("config/languages.json"),
        engines_path=Path("config/engines.example.yaml"),
        max_upload_mb=5,
        max_concurrent_ws=1,
        max_loaded_heavy_models=1,
        default_engine="fake-engine",
    )
    defaults.update(settings_overrides)
    settings = WorkerSettings(**defaults)
    langs = [
        LanguageEntry(code="auto", label="Auto-detect", nativeLabel="Auto", enabled=True),
        LanguageEntry(code="zh", label="Putonghua", nativeLabel="普通话", enabled=True),
        LanguageEntry(
            code="yue",
            label="Cantonese",
            nativeLabel="廣東話 / 粵語",
            enabled=True,
            aliases=["zh-HK"],
        ),
        LanguageEntry(code="en", label="English", nativeLabel="English", enabled=True),
    ]
    configs = [
        EngineConfig(
            id="fake-engine",
            type="fake",
            name="Fake Engine",
            family="test",
            enabled=True,
            heavy=False,
            languages=["auto", "zh", "yue", "en"],
        )
    ]
    return create_app(
        settings=settings,
        languages=langs,
        configs=configs,
        adapter_factories={"fake": FakeEngine},
    )


def test_health_and_capabilities_endpoints() -> None:
    app = _build_test_app()
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.headers["cross-origin-resource-policy"] == "cross-origin"
        assert "access-control-allow-origin" in health.headers
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["mode"] == "worker"
        assert "opencc_available" in hdata

        caps = client.get("/api/capabilities")
        assert caps.status_code == 200
        cdata = caps.json()
        assert cdata["default_engine"] == "fake-engine"
        assert cdata["max_upload_mb"] == 5
        assert cdata["engines"][0]["id"] == "fake-engine"
        assert cdata["languages"][2]["nativeLabel"] == "廣東話 / 粵語"


def test_async_file_transcribe_submit_and_poll_to_completion() -> None:
    app = _build_test_app()
    with TestClient(app) as client:
        resp = client.post(
            "/api/transcribe",
            files={"file": ("clip.wav", _make_wav_bytes(), "audio/wav")},
            data={"engine": "fake-engine", "language": "zh-HK", "itn": "true", "script": "raw"},
        )
        assert resp.status_code == 202
        submitted = resp.json()
        assert submitted["success"] is True
        job_id = submitted["job_id"]

        final_data = None
        for _ in range(50):
            poll = client.get(f"/api/transcribe/{job_id}")
            assert poll.status_code == 200
            data = poll.json()
            if data["status"] == "completed":
                final_data = data
                break
            time.sleep(0.02)

        assert final_data is not None
        assert final_data["text"] == "你好，今日天氣好好。"
        assert final_data["language_detected"] == "yue"
        assert final_data["language_requested"] == "yue"
        assert final_data["segments"][0]["text"] == "你好，今日天氣好好。"

        missing = client.get("/api/transcribe/nonexistent")
        assert missing.status_code == 404
        assert missing.json()["error_code"] == "JOB_NOT_FOUND"
        assert missing.headers["cross-origin-resource-policy"] == "cross-origin"


def test_file_too_large_and_validation_errors_have_cors_and_corp_headers() -> None:
    app = _build_test_app(max_upload_mb=1)
    big_bytes = b"\x00" * (2 * 1024 * 1024)
    with TestClient(app) as client:
        resp = client.post(
            "/api/transcribe",
            files={"file": ("big.wav", big_bytes, "audio/wav")},
            data={"engine": "fake-engine", "language": "zh"},
        )
        assert resp.status_code == 413
        assert resp.json()["error_code"] == "FILE_TOO_LARGE"
        assert resp.headers["cross-origin-resource-policy"] == "cross-origin"
        assert "access-control-allow-origin" in resp.headers

        bad = client.post("/api/transcribe", data={"engine": "fake-engine"})
        assert bad.status_code == 422
        assert bad.headers["cross-origin-resource-policy"] == "cross-origin"
        assert "access-control-allow-origin" in bad.headers


def test_bearer_token_required_when_api_token_set_and_present_on_401_corp() -> None:
    app = _build_test_app(api_token="secret-token")
    with TestClient(app) as client:
        unauth = client.get("/api/capabilities")
        assert unauth.status_code == 401
        assert unauth.json()["error_code"] == "UNAUTHORIZED"
        assert unauth.headers["cross-origin-resource-policy"] == "cross-origin"
        assert "access-control-allow-origin" in unauth.headers

        auth = client.get(
            "/api/capabilities", headers={"Authorization": "Bearer secret-token"}
        )
        assert auth.status_code == 200

        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect("/ws/realtime"):
                pass
        assert exc.value.code == 1008

        with client.websocket_connect("/ws/realtime?token=secret-token") as ws:
            ws.send_json({"type": "start", "engine": "fake-engine", "language": "yue"})
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            ws.send_json({"type": "stop"})
            _ = ws.receive_json()  # final
            done = ws.receive_json()
            assert done["type"] == "done"


def test_ws_realtime_happy_path_start_stream_stop_done() -> None:
    app = _build_test_app()
    with TestClient(app) as client:
        with client.websocket_connect("/ws/realtime") as ws:
            ws.send_json(
                {
                    "type": "start",
                    "engine": "fake-engine",
                    "language": "zh-HK",
                    "sample_rate": 16000,
                    "format": "pcm_s16le",
                    "itn": True,
                    "script": "raw",
                }
            )
            ready = ws.receive_json()
            assert ready == {
                "type": "ready",
                "engine": "fake-engine",
                "realtime_mode": "native-streaming",
            }
            ws.send_bytes(b"\x00\x00" * 1600)
            partial = ws.receive_json()
            assert partial["type"] == "partial"
            assert partial["language"] == "yue"
            ws.send_json({"type": "stop"})
            final_msg = ws.receive_json()
            assert final_msg["type"] == "final"
            assert final_msg["text"] == "你好世界"
            done = ws.receive_json()
            assert done["type"] == "done"


def test_ws_binary_before_start_and_odd_pcm_emit_error_and_release_slot() -> None:
    app = _build_test_app(max_concurrent_ws=1)
    with TestClient(app) as client:
        # 1. Binary frame before start -> structured error + slot released
        with client.websocket_connect("/ws/realtime") as ws:
            ws.send_bytes(b"\x00\x00")
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["error_code"] == "PROTOCOL_ERROR"

        # 2. Odd-length PCM bytes -> structured error + slot released
        with client.websocket_connect("/ws/realtime") as ws:
            ws.send_json({"type": "start", "engine": "fake-engine", "language": "zh"})
            assert ws.receive_json()["type"] == "ready"
            ws.send_bytes(b"\x01\x02\x03")
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["error_code"] == "INVALID_PCM"

        # 3. Subsequent WS connection succeeds immediately (slot wasn't leaked!)
        with client.websocket_connect("/ws/realtime") as ws:
            ws.send_json({"type": "start", "engine": "fake-engine", "language": "zh"})
            assert ws.receive_json()["type"] == "ready"
            ws.send_json({"type": "stop"})
            assert ws.receive_json()["type"] == "final"
            assert ws.receive_json()["type"] == "done"


def test_static_dist_serving_sets_coop_coep_headers_and_spa_fallback(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<html><body>OmniASR</body></html>", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    app = _build_test_app(serve_frontend_dist=str(tmp_path))
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "OmniASR" in root.text
        assert root.headers["cross-origin-opener-policy"] == "same-origin"
        assert root.headers["cross-origin-embedder-policy"] == "credentialless"

        asset = client.get("/assets/app.js")
        assert asset.status_code == 200
        assert asset.headers["cross-origin-opener-policy"] == "same-origin"

        fallback = client.get("/some/client/route")
        assert fallback.status_code == 200
        assert "OmniASR" in fallback.text


def test_unhandled_exception_returns_500_with_cors_and_corp_headers() -> None:
    app = _build_test_app()

    @app.get("/api/boom")
    async def boom():
        raise RuntimeError("kaboom")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/api/boom")
        assert resp.status_code == 500
        assert resp.json()["error_code"] == "INTERNAL_ERROR"
        assert resp.headers["cross-origin-resource-policy"] == "cross-origin"
        assert "access-control-allow-origin" in resp.headers
