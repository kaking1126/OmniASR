from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.util
import json
import ssl
import time
from typing import Any, Callable
from urllib.parse import urlparse

import numpy as np

from app.adapters.base import BaseASREngine, StreamEvent, StreamSession
from app.audio import TARGET_SAMPLE_RATE, float32_to_pcm_s16le_bytes
from app.registry import EngineUnavailableError
from app.schemas import (
    EngineCapability,
    EngineConfig,
    TranscriptionResult,
    TranscriptionSegment,
)

DEFAULT_LANGUAGES = ["zh"]
DEFAULT_CHUNK_SIZE = [5, 10, 5]
OFFLINE_CHUNK_SAMPLES = 9600


def _validate_ws_url(ws_url: str | None) -> tuple[bool, str | None]:
    if not ws_url:
        return False, "ws_url is required for funasr-paraformer-ws (expected ws:// or wss://)."
    parsed = urlparse(ws_url)
    if parsed.scheme not in ("ws", "wss") or not parsed.netloc:
        return (
            False,
            f"Invalid ws_url '{ws_url}': must use ws:// or wss:// scheme with a host.",
        )
    return True, None


def _build_ssl_context(ws_url: str, ssl_verify: bool) -> ssl.SSLContext | None:
    if not ws_url.lower().startswith("wss://"):
        return None
    if ssl_verify:
        return ssl.create_default_context()
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def _translate_funasr_message(
    raw_msg: str | bytes,
    default_lang: str | None,
) -> tuple[StreamEvent | None, bool]:
    if isinstance(raw_msg, bytes):
        raw_msg = raw_msg.decode("utf-8", errors="ignore")
    try:
        payload = json.loads(raw_msg)
    except json.JSONDecodeError:
        return None, False
    if not isinstance(payload, dict):
        return None, False

    is_final_flag = bool(payload.get("is_final", False))
    mode = str(payload.get("mode", "") or "").lower()
    text = str(payload.get("text", "") or "").strip()
    if not text:
        return None, is_final_flag

    if mode in ("2pass-online", "online"):
        event_type = "partial"
    elif mode in ("2pass-offline", "offline"):
        event_type = "final"
    else:
        event_type = "final" if is_final_flag else "partial"

    event = StreamEvent(
        type=event_type,  # type: ignore[arg-type]
        text=text,
        language=default_lang,
    )
    return event, is_final_flag


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class _ParaformerWsStreamSession(StreamSession):
    def __init__(
        self,
        adapter: FunAsrParaformerWsAdapter,
        language: str,
        itn: bool,
    ) -> None:
        self._adapter = adapter
        self._language = language
        self._itn = itn
        self._ws: Any = None
        self._queue: asyncio.Queue[tuple[StreamEvent | None, bool]] = asyncio.Queue()
        self._reader_task: asyncio.Task | None = None
        self._connect_error: str | None = None
        self._error_emitted = False
        self._closed = False
        self._seen_final = False
        self._eof = False

    async def connect(self) -> None:
        url = self._adapter.config.ws_url or ""
        try:
            self._ws = await self._adapter._open_ws(url)
            opts = self._adapter.config.options
            start_frame: dict[str, Any] = {
                "mode": str(opts.get("mode", "2pass")),
                "chunk_size": list(opts.get("chunk_size", DEFAULT_CHUNK_SIZE)),
                "chunk_interval": int(opts.get("chunk_interval", 10)),
                "audio_fs": TARGET_SAMPLE_RATE,
                "wav_name": "stream",
                "is_speaking": True,
                "itn": bool(self._itn),
            }
            hotwords = opts.get("hotwords")
            if hotwords:
                start_frame["hotwords"] = hotwords
            await self._ws.send(json.dumps(start_frame))
            self._reader_task = asyncio.create_task(self._read_loop())
        except Exception as exc:
            self._connect_error = f"Cannot connect to FunASR WS server {url}: {exc}"
            self._ws = None

    async def _read_loop(self) -> None:
        default_lang = None if self._language == "auto" else self._language
        try:
            while not self._closed and self._ws is not None:
                raw_msg = await self._ws.recv()
                event, is_final = _translate_funasr_message(raw_msg, default_lang)
                await self._queue.put((event, is_final))
                if is_final:
                    self._seen_final = True
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        finally:
            self._eof = True
            await self._queue.put((None, True))

    def _drain_nowait(self) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        while True:
            try:
                event, _ = self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if event is not None:
                events.append(event)
        return events

    async def push_audio(self, pcm_s16le: bytes) -> list[StreamEvent]:
        if self._closed:
            return []
        if self._connect_error:
            if self._error_emitted:
                return []
            self._error_emitted = True
            return [
                StreamEvent(
                    type="error",
                    error_code="UPSTREAM_UNREACHABLE",
                    message=self._connect_error,
                )
            ]
        if self._ws is None:
            return []
        if pcm_s16le:
            try:
                await self._ws.send(pcm_s16le)
            except Exception as exc:
                return [
                    StreamEvent(
                        type="error",
                        error_code="UPSTREAM_UNREACHABLE",
                        message=f"FunASR WS send failed ({self._adapter.config.ws_url}): {exc}",
                    )
                ]
        await asyncio.sleep(0)
        return self._drain_nowait()

    async def finish(self) -> list[StreamEvent]:
        if self._closed:
            return []
        if self._connect_error:
            if self._error_emitted:
                return []
            self._error_emitted = True
            return [
                StreamEvent(
                    type="error",
                    error_code="UPSTREAM_UNREACHABLE",
                    message=self._connect_error,
                )
            ]
        if self._ws is None:
            return []

        events = self._drain_nowait()
        try:
            await self._ws.send(json.dumps({"is_speaking": False}))
        except Exception:
            pass

        timeout_sec = float(self._adapter.config.options.get("finish_timeout_sec", 2.0))
        deadline = time.monotonic() + max(0.05, timeout_sec)
        while not self._seen_final and not self._eof:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                event, is_final = await asyncio.wait_for(
                    self._queue.get(), timeout=remaining
                )
            except asyncio.TimeoutError:
                break
            if event is not None:
                events.append(event)
            if is_final:
                break

        events.extend(self._drain_nowait())
        await self.close()
        return events

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
            self._reader_task = None
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None


class FunAsrParaformerWsAdapter(BaseASREngine):
    def __init__(
        self,
        config: EngineConfig,
        ws_connector: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__(config)
        self.heavy = False
        self._ws_connector = ws_connector

    def _languages(self) -> list[str]:
        return (
            list(self.config.languages)
            if self.config.languages
            else list(DEFAULT_LANGUAGES)
        )

    def _is_available(self) -> tuple[bool, str | None]:
        url_ok, url_reason = _validate_ws_url(self.config.ws_url)
        if not url_ok:
            return False, url_reason
        if self._ws_connector is None and importlib.util.find_spec("websockets") is None:
            return (
                False,
                "websockets package is not installed; install worker/requirements-core.txt",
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
            realtime_mode="2pass",
            languages=self._languages(),
            loaded=self.loaded,
            heavy=False,
        )

    async def _open_ws(self, url: str) -> Any:
        url_ok, url_reason = _validate_ws_url(url)
        if not url_ok:
            raise EngineUnavailableError(url_reason or "Invalid ws_url")
        opts = self.config.options
        open_timeout = float(opts.get("connect_timeout_sec", 5.0))
        ssl_verify = bool(opts.get("ssl_verify", True))
        ssl_ctx = _build_ssl_context(url, ssl_verify)
        kwargs: dict[str, Any] = {"open_timeout": open_timeout}
        if ssl_ctx is not None:
            kwargs["ssl"] = ssl_ctx

        if self._ws_connector is not None:
            return await self._ws_connector(url, **kwargs)
        from websockets.asyncio.client import connect

        return await connect(url, **kwargs)

    def load(self) -> None:
        available, reason = self._is_available()
        if not available:
            raise EngineUnavailableError(reason or "FunASR WS adapter unavailable.")
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    async def _transcribe_file_async(
        self,
        audio_f32: np.ndarray,
        language: str,
        itn: bool,
    ) -> TranscriptionResult:
        arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        lang_out = None if language == "auto" else language
        if arr.size == 0:
            return TranscriptionResult(
                text="",
                segments=[],
                language_detected=lang_out,
                duration_sec=0.0,
                processing_sec=0.0,
            )

        url = self.config.ws_url or ""
        t0 = time.perf_counter()
        try:
            ws = await self._open_ws(url)
        except Exception as exc:
            raise EngineUnavailableError(
                f"Cannot connect to FunASR WS server {url}: {exc}"
            ) from exc

        opts = self.config.options
        texts: list[str] = []
        try:
            start_frame: dict[str, Any] = {
                "mode": "offline",
                "chunk_size": list(opts.get("chunk_size", DEFAULT_CHUNK_SIZE)),
                "chunk_interval": int(opts.get("chunk_interval", 10)),
                "audio_fs": TARGET_SAMPLE_RATE,
                "wav_name": "file",
                "is_speaking": True,
                "itn": bool(itn),
            }
            hotwords = opts.get("hotwords")
            if hotwords:
                start_frame["hotwords"] = hotwords
            await ws.send(json.dumps(start_frame))

            for offset in range(0, arr.size, OFFLINE_CHUNK_SAMPLES):
                pcm = float32_to_pcm_s16le_bytes(arr[offset : offset + OFFLINE_CHUNK_SAMPLES])
                if pcm:
                    await ws.send(pcm)
            await ws.send(json.dumps({"is_speaking": False}))

            recv_timeout = float(opts.get("recv_timeout_sec", 30.0))
            deadline = time.monotonic() + max(0.1, recv_timeout)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=remaining)
                except (asyncio.TimeoutError, EOFError, StopAsyncIteration, ConnectionError, OSError):
                    break
                except Exception:
                    break
                event, is_final = _translate_funasr_message(raw_msg, lang_out)
                if event is not None and event.text:
                    texts.append(event.text)
                if is_final:
                    break
        finally:
            try:
                await ws.close()
            except Exception:
                pass

        full_text = " ".join(texts).strip() if len(texts) > 1 else (texts[0] if texts else "")
        processing_sec = round(time.perf_counter() - t0, 3)
        duration_sec = round(float(arr.size) / TARGET_SAMPLE_RATE, 3)
        segments = (
            [
                TranscriptionSegment(
                    start=0.0,
                    end=duration_sec,
                    text=full_text,
                    language=lang_out,
                )
            ]
            if full_text
            else []
        )
        return TranscriptionResult(
            text=full_text,
            segments=segments,
            language_detected=lang_out,
            duration_sec=duration_sec,
            processing_sec=processing_sec,
        )

    def transcribe_file(
        self,
        audio_f32: np.ndarray,
        language: str,
        itn: bool,
    ) -> TranscriptionResult:
        available, reason = self._is_available()
        if not available:
            raise EngineUnavailableError(reason or "FunASR WS adapter unavailable.")
        return _run_coro_sync(self._transcribe_file_async(audio_f32, language, itn))

    async def create_stream_session(
        self,
        language: str,
        itn: bool,
    ) -> StreamSession:
        available, reason = self._is_available()
        if not available:
            raise EngineUnavailableError(reason or "FunASR WS adapter unavailable.")
        session = _ParaformerWsStreamSession(self, language=language, itn=itn)
        await session.connect()
        return session
