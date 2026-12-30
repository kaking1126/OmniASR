from __future__ import annotations

import asyncio
import concurrent.futures
import io
import os
import time
import wave
from typing import Any
from urllib.parse import urlparse

import httpx
import numpy as np

from app.adapters.base import BaseASREngine, StreamEvent, StreamSession
from app.audio import (
    TARGET_SAMPLE_RATE,
    float32_to_pcm_s16le_bytes,
    pcm_s16le_bytes_to_float32,
)
from app.registry import EngineUnavailableError
from app.schemas import (
    EngineCapability,
    EngineConfig,
    TranscriptionResult,
    TranscriptionSegment,
)

DEFAULT_LANGUAGES = ["auto", "zh", "yue", "en"]
DEFAULT_MODEL = "whisper-1"


def _validate_base_url(base_url: str | None) -> tuple[bool, str | None]:
    if not base_url:
        return (
            False,
            "base_url is required for openai-compat adapter (expected http:// or https://).",
        )
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return (
            False,
            f"Invalid base_url '{base_url}': must use http:// or https:// scheme with a host.",
        )
    return True, None


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class _OpenAiCompatStreamSession(StreamSession):
    def __init__(
        self,
        adapter: OpenAiCompatAdapter,
        language: str,
        itn: bool,
    ) -> None:
        self._adapter = adapter
        self._language = language
        self._itn = itn
        opts = adapter.config.options
        self._partial_interval_samples = max(
            1, int(float(opts.get("partial_interval_sec", 1.0)) * TARGET_SAMPLE_RATE)
        )
        self._silence_end_samples = max(
            1, int(float(opts.get("silence_end_sec", 0.8)) * TARGET_SAMPLE_RATE)
        )
        self._max_utterance_samples = max(
            self._partial_interval_samples,
            int(float(opts.get("max_utterance_sec", 20.0)) * TARGET_SAMPLE_RATE),
        )
        self._rms_threshold = float(opts.get("vad_rms_threshold", 0.015))
        self._frame_samples = max(1, int(0.05 * TARGET_SAMPLE_RATE))

        self._speech_chunks: list[np.ndarray] = []
        self._buffered_samples = 0
        self._in_speech = False
        self._silence_samples = 0
        self._samples_since_partial = 0
        self._total_samples = 0
        self._utterance_start_sample = 0
        self._closed = False

    def _reset_utterance(self) -> None:
        self._speech_chunks.clear()
        self._buffered_samples = 0
        self._in_speech = False
        self._silence_samples = 0
        self._samples_since_partial = 0

    async def _infer_buffer(self, event_type: str) -> StreamEvent | None:
        if not self._speech_chunks:
            return None
        audio = np.concatenate(self._speech_chunks).astype(np.float32)
        start_sec = round(self._utterance_start_sample / TARGET_SAMPLE_RATE, 3)
        end_sec = round(
            (self._utterance_start_sample + len(audio)) / TARGET_SAMPLE_RATE, 3
        )
        res = await self._adapter._transcribe_async(audio, self._language, self._itn)
        text = res.text.strip()
        if not text:
            return None
        return StreamEvent(
            type=event_type,  # type: ignore[arg-type]
            text=text,
            language=res.language_detected,
            start=start_sec,
            end=end_sec,
        )

    async def push_audio(self, pcm_s16le: bytes) -> list[StreamEvent]:
        if self._closed or not pcm_s16le:
            return []
        samples = pcm_s16le_bytes_to_float32(pcm_s16le)
        events: list[StreamEvent] = []
        offset = 0
        while offset < len(samples):
            frame = samples[offset : offset + self._frame_samples]
            frame_len = len(frame)
            rms = float(np.sqrt(np.mean(np.square(frame)))) if frame_len else 0.0

            if rms >= self._rms_threshold:
                if not self._in_speech:
                    self._in_speech = True
                    self._utterance_start_sample = self._total_samples
                    self._speech_chunks.clear()
                    self._buffered_samples = 0
                    self._samples_since_partial = 0
                self._silence_samples = 0
                self._speech_chunks.append(frame)
                self._buffered_samples += frame_len
                self._samples_since_partial += frame_len

                if self._buffered_samples >= self._max_utterance_samples:
                    event = await self._infer_buffer("final")
                    if event is not None:
                        events.append(event)
                    self._reset_utterance()
                elif self._samples_since_partial >= self._partial_interval_samples:
                    event = await self._infer_buffer("partial")
                    if event is not None:
                        events.append(event)
                    self._samples_since_partial = 0
            elif self._in_speech:
                self._speech_chunks.append(frame)
                self._buffered_samples += frame_len
                self._silence_samples += frame_len
                if self._silence_samples >= self._silence_end_samples:
                    event = await self._infer_buffer("final")
                    if event is not None:
                        events.append(event)
                    self._reset_utterance()

            self._total_samples += frame_len
            offset += frame_len

        return events

    async def finish(self) -> list[StreamEvent]:
        if self._closed or not self._in_speech or not self._speech_chunks:
            return []
        event = await self._infer_buffer("final")
        self._reset_utterance()
        return [event] if event is not None else []

    async def close(self) -> None:
        self._closed = True
        self._reset_utterance()


class OpenAiCompatAdapter(BaseASREngine):
    def __init__(
        self,
        config: EngineConfig,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(config)
        self.heavy = False
        self._http_client = http_client

    def _languages(self) -> list[str]:
        return (
            list(self.config.languages)
            if self.config.languages
            else list(DEFAULT_LANGUAGES)
        )

    def _is_available(self) -> tuple[bool, str | None]:
        return _validate_base_url(self.config.base_url)

    def _transcription_url(self) -> str:
        base = (self.config.base_url or "").rstrip("/")
        if base.endswith("/v1"):
            return f"{base}/audio/transcriptions"
        return f"{base}/v1/audio/transcriptions"

    @staticmethod
    def _encode_wav_bytes(
        audio_f32: np.ndarray,
        sample_rate: int = TARGET_SAMPLE_RATE,
    ) -> bytes:
        pcm_bytes = float32_to_pcm_s16le_bytes(audio_f32)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return buf.getvalue()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.config.api_key_env:
            token = os.getenv(self.config.api_key_env, "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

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
            realtime_mode="vad-chunked",
            languages=self._languages(),
            loaded=self.loaded,
            heavy=False,
        )

    def load(self) -> None:
        available, reason = self._is_available()
        if not available:
            raise EngineUnavailableError(reason or "OpenAI-compat adapter unavailable.")
        self.loaded = True

    def unload(self) -> None:
        # Caller owns any injected http_client; per-call clients close automatically.
        self.loaded = False

    async def _transcribe_async(
        self,
        audio_f32: np.ndarray,
        language: str,
        itn: bool,
    ) -> TranscriptionResult:
        available, reason = self._is_available()
        if not available:
            raise EngineUnavailableError(reason or "OpenAI-compat adapter unavailable.")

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

        wav_bytes = self._encode_wav_bytes(arr)
        url = self._transcription_url()
        form_data: dict[str, str] = {
            "model": self.config.model or DEFAULT_MODEL,
        }
        response_format = self.config.options.get("response_format")
        if response_format:
            form_data["response_format"] = str(response_format)
        if language and language != "auto":
            form_data["language"] = language

        files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
        headers = self._headers()
        timeout_sec = float(self.config.options.get("timeout_sec", 60.0))

        t0 = time.perf_counter()
        try:
            if self._http_client is not None:
                response = await self._http_client.post(
                    url,
                    data=form_data,
                    files=files,
                    headers=headers,
                    timeout=timeout_sec,
                )
            else:
                async with httpx.AsyncClient(timeout=timeout_sec) as client:
                    response = await client.post(
                        url,
                        data=form_data,
                        files=files,
                        headers=headers,
                    )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise EngineUnavailableError(
                f"OpenAI-compatible ASR request to {url} failed: {exc}"
            ) from exc

        processing_sec = round(time.perf_counter() - t0, 3)
        duration_sec = round(float(arr.size) / TARGET_SAMPLE_RATE, 3)

        payload = response.json()
        text = str(payload.get("text", "") or "").strip()
        detected_lang = payload.get("language") or lang_out
        segments: list[TranscriptionSegment] = []
        raw_segments = payload.get("segments")
        if isinstance(raw_segments, list):
            for seg in raw_segments:
                if not isinstance(seg, dict):
                    continue
                seg_text = str(seg.get("text", "") or "").strip()
                if not seg_text:
                    continue
                segments.append(
                    TranscriptionSegment(
                        start=round(float(seg.get("start", 0.0)), 3),
                        end=round(float(seg.get("end", 0.0)), 3),
                        text=seg_text,
                        language=detected_lang,
                    )
                )
        if not segments and text:
            segments.append(
                TranscriptionSegment(
                    start=0.0,
                    end=duration_sec,
                    text=text,
                    language=detected_lang,
                )
            )
        return TranscriptionResult(
            text=text,
            segments=segments,
            language_detected=detected_lang,
            duration_sec=duration_sec,
            processing_sec=processing_sec,
        )

    def transcribe_file(
        self,
        audio_f32: np.ndarray,
        language: str,
        itn: bool,
    ) -> TranscriptionResult:
        return _run_coro_sync(self._transcribe_async(audio_f32, language, itn))

    async def create_stream_session(
        self,
        language: str,
        itn: bool,
    ) -> StreamSession:
        available, reason = self._is_available()
        if not available:
            raise EngineUnavailableError(reason or "OpenAI-compat adapter unavailable.")
        return _OpenAiCompatStreamSession(self, language=language, itn=itn)
