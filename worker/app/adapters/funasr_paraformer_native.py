from __future__ import annotations

import asyncio
import importlib.util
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

DEFAULT_LANGUAGES = ["zh"]
DEFAULT_MODEL = "paraformer-zh-streaming"
DEFAULT_CHUNK_SIZE = [0, 10, 5]
SAMPLES_PER_CHUNK_UNIT = 960  # 60 ms at 16 kHz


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


def _extract_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return str(result.get("text", "") or "")
    if isinstance(result, list):
        parts: list[str] = []
        for item in result:
            if isinstance(item, dict):
                parts.append(str(item.get("text", "") or ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


class _ParaformerNativeStreamSession(StreamSession):
    def __init__(
        self,
        adapter: FunAsrParaformerNativeAdapter,
        language: str,
        itn: bool,
    ) -> None:
        self._adapter = adapter
        self._language = language
        self._itn = itn
        self._cache: dict[str, Any] = {}
        self._buffer = np.zeros(0, dtype=np.float32)
        self._accumulated_text = ""
        self._total_samples = 0
        self._closed = False

    def _run_chunk(self, chunk: np.ndarray, is_final: bool) -> str:
        res = self._adapter._model.generate(
            input=chunk,
            cache=self._cache,
            is_final=is_final,
            chunk_size=list(self._adapter._chunk_size),
            encoder_chunk_look_back=self._adapter._encoder_chunk_look_back,
            decoder_chunk_look_back=self._adapter._decoder_chunk_look_back,
        )
        return _extract_text(res)

    async def push_audio(self, pcm_s16le: bytes) -> list[StreamEvent]:
        if self._closed or not pcm_s16le:
            return []
        incoming = pcm_s16le_bytes_to_float32(pcm_s16le)
        if incoming.size == 0:
            return []
        self._buffer = np.concatenate([self._buffer, incoming])

        events: list[StreamEvent] = []
        stride = self._adapter._chunk_stride
        lang = None if self._language == "auto" else self._language
        while self._buffer.size >= stride:
            chunk = self._buffer[:stride]
            self._buffer = self._buffer[stride:]
            chunk_start = round(self._total_samples / TARGET_SAMPLE_RATE, 3)
            self._total_samples += int(chunk.size)
            chunk_end = round(self._total_samples / TARGET_SAMPLE_RATE, 3)

            piece = await asyncio.to_thread(self._run_chunk, chunk, False)
            if piece:
                self._accumulated_text += piece
                events.append(
                    StreamEvent(
                        type="partial",
                        text=self._accumulated_text,
                        language=lang,
                        start=chunk_start,
                        end=chunk_end,
                    )
                )
        return events

    async def finish(self) -> list[StreamEvent]:
        if self._closed:
            return []
        if self._total_samples == 0 and self._buffer.size == 0:
            return []

        remaining = self._buffer
        self._buffer = np.zeros(0, dtype=np.float32)
        self._total_samples += int(remaining.size)
        piece = await asyncio.to_thread(self._run_chunk, remaining, True)
        if piece:
            self._accumulated_text += piece

        final_text = self._adapter._apply_punc(self._accumulated_text).strip()
        self._cache.clear()
        self._accumulated_text = ""
        if not final_text:
            return []

        lang = None if self._language == "auto" else self._language
        return [
            StreamEvent(
                type="final",
                text=final_text,
                language=lang,
                start=0.0,
                end=round(self._total_samples / TARGET_SAMPLE_RATE, 3),
            )
        ]

    async def close(self) -> None:
        self._closed = True
        self._buffer = np.zeros(0, dtype=np.float32)
        self._cache.clear()
        self._accumulated_text = ""


class FunAsrParaformerNativeAdapter(BaseASREngine):
    def __init__(
        self,
        config: EngineConfig,
        model_loader: Callable[[EngineConfig], Any] | None = None,
    ) -> None:
        super().__init__(config)
        self._model_loader = model_loader
        self._model: Any = None
        self._offline_model: Any = None
        self._punc_model: Any = None
        self._vad_model: Any = None

        raw_chunk_size = config.options.get("chunk_size", DEFAULT_CHUNK_SIZE)
        if isinstance(raw_chunk_size, (list, tuple)) and len(raw_chunk_size) == 3:
            self._chunk_size = [int(x) for x in raw_chunk_size]
        else:
            self._chunk_size = list(DEFAULT_CHUNK_SIZE)
        self._encoder_chunk_look_back = int(
            config.options.get("encoder_chunk_look_back", 4)
        )
        self._decoder_chunk_look_back = int(
            config.options.get("decoder_chunk_look_back", 1)
        )
        self._chunk_stride = max(1, self._chunk_size[1]) * SAMPLES_PER_CHUNK_UNIT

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
            realtime_mode="native-streaming",
            languages=self._languages(),
            loaded=self.loaded,
            heavy=self.heavy,
        )

    def load(self) -> None:
        if self.loaded and self._model is not None:
            return
        if self._model_loader is not None:
            loaded = self._model_loader(self.config)
            if isinstance(loaded, dict):
                self._model = loaded.get("streaming")
                self._offline_model = loaded.get("offline")
                self._punc_model = loaded.get("punc")
                self._vad_model = loaded.get("vad")
            else:
                self._model = loaded
            self.loaded = True
            return

        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise EngineUnavailableError(
                "funasr package is not installed; install worker/requirements-funasr.txt"
            ) from exc

        device = _resolve_device(self.config.device)
        streaming_model_id = self.config.model_dir or self.config.model or DEFAULT_MODEL
        self._model = AutoModel(
            model=streaming_model_id,
            device=device,
            disable_update=True,
        )

        opts = self.config.options
        offline_model_id = opts.get("offline_model")
        vad_model_id = opts.get("vad_model")
        punc_model_id = opts.get("punc_model")

        if offline_model_id:
            offline_kwargs: dict[str, Any] = {
                "model": offline_model_id,
                "device": device,
                "disable_update": True,
            }
            if vad_model_id:
                offline_kwargs["vad_model"] = vad_model_id
            if punc_model_id:
                offline_kwargs["punc_model"] = punc_model_id
            self._offline_model = AutoModel(**offline_kwargs)
        elif punc_model_id:
            self._punc_model = AutoModel(
                model=punc_model_id,
                device=device,
                disable_update=True,
            )

        if vad_model_id and not offline_model_id:
            self._vad_model = AutoModel(
                model=vad_model_id,
                device=device,
                disable_update=True,
            )

        self.loaded = True

    def unload(self) -> None:
        self._model = None
        self._offline_model = None
        self._punc_model = None
        self._vad_model = None
        self.loaded = False

    def _apply_punc(self, text: str) -> str:
        if not text or self._punc_model is None:
            return text
        try:
            punc_res = self._punc_model.generate(input=text)
            punctuated = _extract_text(punc_res).strip()
            return punctuated or text
        except Exception:
            return text

    def transcribe_file(
        self,
        audio_f32: np.ndarray,
        language: str,
        itn: bool,
    ) -> TranscriptionResult:
        if not self.loaded or self._model is None:
            self.load()
        arr = np.asarray(audio_f32, dtype=np.float32).reshape(-1)
        lang_out = "zh" if language == "auto" else language
        if arr.size == 0:
            return TranscriptionResult(
                text="",
                segments=[],
                language_detected=lang_out,
                duration_sec=0.0,
                processing_sec=0.0,
            )

        t0 = time.perf_counter()
        if self._offline_model is not None:
            raw_res = self._offline_model.generate(input=arr)
            text = _extract_text(raw_res).strip()
        else:
            cache: dict[str, Any] = {}
            parts: list[str] = []
            stride = self._chunk_stride
            total_chunks = max(1, (arr.size + stride - 1) // stride)
            for idx in range(total_chunks):
                start = idx * stride
                chunk = arr[start : start + stride]
                is_final = idx == total_chunks - 1
                res = self._model.generate(
                    input=chunk,
                    cache=cache,
                    is_final=is_final,
                    chunk_size=list(self._chunk_size),
                    encoder_chunk_look_back=self._encoder_chunk_look_back,
                    decoder_chunk_look_back=self._decoder_chunk_look_back,
                )
                piece = _extract_text(res)
                if piece:
                    parts.append(piece)
            text = self._apply_punc("".join(parts)).strip()

        processing_sec = round(time.perf_counter() - t0, 3)
        duration_sec = round(float(arr.size) / TARGET_SAMPLE_RATE, 3)
        segments = (
            [
                TranscriptionSegment(
                    start=0.0,
                    end=duration_sec,
                    text=text,
                    language=lang_out,
                )
            ]
            if text
            else []
        )
        return TranscriptionResult(
            text=text,
            segments=segments,
            language_detected=lang_out,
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
        return _ParaformerNativeStreamSession(self, language=language, itn=itn)
