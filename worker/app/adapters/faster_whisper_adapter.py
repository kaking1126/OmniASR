from __future__ import annotations

import asyncio
import importlib.util
import time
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
DEFAULT_MODEL_SIZE = "large-v3-turbo"


def whisper_supports_cantonese(model_size: str) -> bool:
    return "large-v3" in (model_size or "").lower()


def _resolve_device_and_compute(device: str, compute_type: str) -> tuple[str, str]:
    resolved_device = device or "auto"
    if resolved_device == "auto":
        resolved_device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                resolved_device = "cuda"
        except Exception:
            pass
    resolved_compute = compute_type or "auto"
    if resolved_compute == "auto":
        resolved_compute = "float16" if resolved_device == "cuda" else "int8"
    return resolved_device, resolved_compute


class _FasterWhisperStreamSession(StreamSession):
    def __init__(
        self,
        adapter: FasterWhisperAdapter,
        language: str,
        itn: bool,
    ) -> None:
        self._adapter = adapter
        self._language = language
        self._itn = itn
        opts = adapter.config.options
        self._partial_interval_samples = max(
            1, int(float(opts.get("partial_interval_sec", 0.8)) * TARGET_SAMPLE_RATE)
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
        res = await asyncio.to_thread(
            self._adapter._transcribe_internal,
            audio,
            self._language,
            False,  # condition_on_previous_text MUST be False for streaming chunks
        )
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


class FasterWhisperAdapter(BaseASREngine):
    def __init__(
        self,
        config: EngineConfig,
        model_loader: Callable[[EngineConfig], Any] | None = None,
    ) -> None:
        super().__init__(config)
        self._model_loader = model_loader
        self._model: Any = None
        self._model_size = config.model_size or config.model or DEFAULT_MODEL_SIZE

    def _effective_languages(self) -> list[str]:
        base = (
            list(self.config.languages)
            if self.config.languages
            else list(DEFAULT_LANGUAGES)
        )
        if not whisper_supports_cantonese(self._model_size):
            base = [lang for lang in base if lang != "yue"]
        return base

    def _is_available(self) -> tuple[bool, str | None]:
        if self._model_loader is not None:
            return True, None
        if importlib.util.find_spec("faster_whisper") is None:
            return (
                False,
                "faster-whisper package is not installed; install worker/requirements-whisper.txt",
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
            realtime_mode="vad-chunked",
            languages=self._effective_languages(),
            loaded=self.loaded,
            heavy=self.heavy,
        )

    def load(self) -> None:
        if self.loaded and self._model is not None:
            return
        if self._model_loader is not None:
            self._model = self._model_loader(self.config)
            self.loaded = True
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise EngineUnavailableError(
                "faster-whisper package is not installed; install worker/requirements-whisper.txt"
            ) from exc

        device, compute_type = _resolve_device_and_compute(
            self.config.device,
            str(self.config.options.get("compute_type", "auto")),
        )
        self._model = WhisperModel(
            self.config.model_dir or self._model_size,
            device=device,
            compute_type=compute_type,
        )
        self.loaded = True

    def unload(self) -> None:
        self._model = None
        self.loaded = False

    def _transcribe_internal(
        self,
        audio_f32: np.ndarray,
        language: str,
        condition_on_previous_text: bool,
    ) -> TranscriptionResult:
        if language == "yue" and not whisper_supports_cantonese(self._model_size):
            raise UnsupportedLanguageError(
                f"Faster-Whisper model '{self._model_size}' does not support Cantonese ('yue'); use large-v3 or large-v3-turbo."
            )
        if not self.loaded or self._model is None:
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

        whisper_lang = None if not language or language == "auto" else language
        t0 = time.perf_counter()
        raw_segments, info = self._model.transcribe(
            arr,
            language=whisper_lang,
            vad_filter=True,
            condition_on_previous_text=condition_on_previous_text,
        )
        raw_list = list(raw_segments)
        processing_sec = round(time.perf_counter() - t0, 3)
        duration_sec = round(float(arr.size) / TARGET_SAMPLE_RATE, 3)

        detected_lang = getattr(info, "language", None) or whisper_lang
        segments: list[TranscriptionSegment] = []
        raw_parts: list[str] = []
        for seg in raw_list:
            seg_raw = str(getattr(seg, "text", "") or "")
            seg_clean = seg_raw.strip()
            if not seg_clean:
                continue
            raw_parts.append(seg_raw)
            segments.append(
                TranscriptionSegment(
                    start=round(float(getattr(seg, "start", 0.0)), 3),
                    end=round(float(getattr(seg, "end", 0.0)), 3),
                    text=seg_clean,
                    language=detected_lang,
                )
            )
        full_text = "".join(raw_parts).strip()
        return TranscriptionResult(
            text=full_text,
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
        return self._transcribe_internal(
            audio_f32=audio_f32,
            language=language,
            condition_on_previous_text=bool(
                self.config.options.get("condition_on_previous_text", True)
            ),
        )

    async def create_stream_session(
        self,
        language: str,
        itn: bool,
    ) -> StreamSession:
        if language == "yue" and not whisper_supports_cantonese(self._model_size):
            raise UnsupportedLanguageError(
                f"Faster-Whisper model '{self._model_size}' does not support Cantonese ('yue'); use large-v3 or large-v3-turbo."
            )
        if not self.loaded or self._model is None:
            await asyncio.to_thread(self.load)
        return _FasterWhisperStreamSession(self, language=language, itn=itn)
