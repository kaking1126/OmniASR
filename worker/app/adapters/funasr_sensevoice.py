from __future__ import annotations

import asyncio
import importlib.util
import re
import time
from typing import Any, Callable

import numpy as np

from app.adapters.base import BaseASREngine, StreamEvent, StreamSession
from app.audio import TARGET_SAMPLE_RATE, pcm_s16le_bytes_to_float32
from app.registry import EngineUnavailableError
from app.schemas import (
    EngineCapability,
    EngineConfig,
    TranscriptionResult,
    TranscriptionSegment,
)

DEFAULT_LANGUAGES = ["auto", "zh", "yue", "en"]
DEFAULT_MODEL = "iic/SenseVoiceSmall"

_TAG_RE = re.compile(r"<\|([^|]+)\|>")
_KNOWN_LANG_TAGS = {
    "zh",
    "yue",
    "en",
    "ja",
    "ko",
    "fr",
    "de",
    "es",
    "it",
    "pt",
    "ru",
    "th",
    "vi",
    "ar",
    "id",
    "ms",
    "hi",
    "tr",
    "uk",
    "nl",
    "pl",
}


def strip_sensevoice_tags(raw_text: str) -> tuple[str, str | None]:
    if not raw_text:
        return "", None
    detected_lang: str | None = None
    for match in _TAG_RE.finditer(raw_text):
        token = match.group(1).strip().lower()
        if detected_lang is None and token in _KNOWN_LANG_TAGS:
            detected_lang = token
    cleaned = _TAG_RE.sub("", raw_text).strip()
    return cleaned, detected_lang


def _resolve_device(device: str) -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def _extract_raw_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return str(result.get("text", "") or "")
    if isinstance(result, list) and result:
        parts: list[str] = []
        for item in result:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


class _SenseVoiceStreamSession(StreamSession):
    def __init__(
        self,
        adapter: FunAsrSenseVoiceAdapter,
        language: str,
        itn: bool,
    ) -> None:
        self._adapter = adapter
        self._language = language
        self._itn = itn
        opts = adapter.config.options
        self._partial_interval_samples = max(
            1, int(float(opts.get("partial_interval_sec", 0.6)) * TARGET_SAMPLE_RATE)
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
            self._adapter.transcribe_file, audio, self._language, self._itn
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


class FunAsrSenseVoiceAdapter(BaseASREngine):
    def __init__(
        self,
        config: EngineConfig,
        model_loader: Callable[[EngineConfig], Any] | None = None,
    ) -> None:
        super().__init__(config)
        self._model_loader = model_loader
        self._model: Any = None

    def _languages(self) -> list[str]:
        return (
            list(self.config.languages)
            if self.config.languages
            else list(DEFAULT_LANGUAGES)
        )

    def _is_available(self) -> tuple[bool, str | None]:
        if self._model_loader is not None:
            return True, None
        if importlib.util.find_spec("funasr") is None:
            return (
                False,
                "funasr package is not installed; install worker/requirements-funasr.txt",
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
            languages=self._languages(),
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
            from funasr import AutoModel
        except ImportError as exc:
            raise EngineUnavailableError(
                "funasr package is not installed; install worker/requirements-funasr.txt"
            ) from exc

        kwargs: dict[str, Any] = {
            "model": self.config.model_dir or self.config.model or DEFAULT_MODEL,
            "device": _resolve_device(self.config.device),
            "disable_update": True,
        }
        vad_model = self.config.options.get("vad_model")
        if vad_model:
            kwargs["vad_model"] = vad_model
            kwargs["vad_kwargs"] = self.config.options.get(
                "vad_kwargs", {"max_single_segment_time": 30000}
            )
        self._model = AutoModel(**kwargs)
        self.loaded = True

    def unload(self) -> None:
        self._model = None
        self.loaded = False

    def transcribe_file(
        self,
        audio_f32: np.ndarray,
        language: str,
        itn: bool,
    ) -> TranscriptionResult:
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

        t0 = time.perf_counter()
        raw_result = self._model.generate(
            input=arr,
            language=language or "auto",
            use_itn=bool(itn),
            batch_size_s=int(self.config.options.get("batch_size_s", 60)),
            merge_vad=True,
            merge_length_s=int(self.config.options.get("merge_length_s", 15)),
        )
        processing_sec = round(time.perf_counter() - t0, 3)
        duration_sec = round(float(arr.size) / TARGET_SAMPLE_RATE, 3)

        clean_text, detected_lang = strip_sensevoice_tags(_extract_raw_text(raw_result))
        final_lang = detected_lang or (None if language == "auto" else language)

        segments: list[TranscriptionSegment] = []
        if isinstance(raw_result, list) and raw_result and isinstance(raw_result[0], dict):
            sentence_info = raw_result[0].get("sentence_info")
            if isinstance(sentence_info, list) and sentence_info:
                for sent in sentence_info:
                    s_text, s_lang = strip_sensevoice_tags(str(sent.get("text", "")))
                    if not s_text:
                        continue
                    segments.append(
                        TranscriptionSegment(
                            start=round(float(sent.get("start", 0.0)) / 1000.0, 3),
                            end=round(float(sent.get("end", 0.0)) / 1000.0, 3),
                            text=s_text,
                            language=s_lang or final_lang,
                        )
                    )
        if not segments and clean_text:
            segments.append(
                TranscriptionSegment(
                    start=0.0,
                    end=duration_sec,
                    text=clean_text,
                    language=final_lang,
                )
            )

        return TranscriptionResult(
            text=clean_text,
            segments=segments,
            language_detected=final_lang,
            duration_sec=duration_sec,
            processing_sec=processing_sec,
        )

    async def create_stream_session(
        self,
        language: str,
        itn: bool,
    ) -> StreamSession:
        if not self.loaded or self._model is None:
            await asyncio.to_thread(self.load)
        return _SenseVoiceStreamSession(self, language=language, itn=itn)
