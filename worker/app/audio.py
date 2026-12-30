from __future__ import annotations

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np

TARGET_SAMPLE_RATE = 16000


class AudioDecodeError(Exception):
    def __init__(self, message: str, error_code: str = "DECODE_FAILED") -> None:
        super().__init__(message)
        self.error_code = error_code


def pcm_s16le_bytes_to_float32(data: bytes) -> np.ndarray:
    if len(data) % 2 != 0:
        raise AudioDecodeError(
            "PCM S16LE byte length must be even.",
            error_code="INVALID_PCM",
        )
    if not data:
        return np.zeros(0, dtype=np.float32)
    return (np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0).copy()


def float32_to_pcm_s16le_bytes(samples: np.ndarray) -> bytes:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return b""
    clipped = np.clip(arr, -1.0, 1.0)
    return np.round(clipped * 32767.0).astype("<i2").tobytes()


def resample_mono(
    samples: np.ndarray,
    orig_sr: int,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    if arr.size == 0 or orig_sr == target_sr:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if orig_sr <= 0 or target_sr <= 0:
        raise AudioDecodeError(
            f"Invalid sample rate conversion: {orig_sr} -> {target_sr}",
            error_code="DECODE_FAILED",
        )
    out_len = max(1, int(round(arr.size * target_sr / orig_sr)))
    if arr.size == 1:
        return np.full(out_len, arr[0], dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
    resampled = np.interp(x_new, x_old, arr).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def _decode_with_soundfile(data: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf

    samples, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1).astype(np.float32)
    return mono, int(sr)


def _decode_with_pyav(data: bytes) -> np.ndarray:
    import av

    chunks: list[np.ndarray] = []
    with av.open(io.BytesIO(data)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise AudioDecodeError("No audio stream found in media file.")
        resampler = av.AudioResampler(
            format="flt",
            layout="mono",
            rate=TARGET_SAMPLE_RATE,
        )
        for frame in container.decode(audio_streams[0]):
            resampled_frames = resampler.resample(frame)
            if resampled_frames is None:
                continue
            if not isinstance(resampled_frames, list):
                resampled_frames = [resampled_frames]
            for rframe in resampled_frames:
                arr = rframe.to_ndarray().reshape(-1).astype(np.float32)
                if arr.size:
                    chunks.append(arr)
        flushed = resampler.resample(None)
        if flushed:
            if not isinstance(flushed, list):
                flushed = [flushed]
            for rframe in flushed:
                arr = rframe.to_ndarray().reshape(-1).astype(np.float32)
                if arr.size:
                    chunks.append(arr)
    if not chunks:
        raise AudioDecodeError("Decoded audio stream is empty.")
    return np.clip(np.concatenate(chunks), -1.0, 1.0).astype(np.float32)


def _decode_with_ffmpeg(data: bytes) -> np.ndarray:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise AudioDecodeError("ffmpeg binary not available.")
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SAMPLE_RATE),
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise AudioDecodeError(f"ffmpeg decode failed: {stderr or proc.returncode}")
    return np.clip(
        np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32).copy(),
        -1.0,
        1.0,
    )


def decode_audio_bytes(data: bytes, filename: str = "") -> tuple[np.ndarray, float]:
    if not data:
        raise AudioDecodeError("Uploaded audio file is empty.", error_code="EMPTY_AUDIO")

    ext = Path(filename).suffix.lower() if filename else ""
    if ext == ".pcm":
        samples = pcm_s16le_bytes_to_float32(data)
        return samples, float(len(samples)) / TARGET_SAMPLE_RATE

    errors: list[str] = []
    try:
        mono, sr = _decode_with_soundfile(data)
        samples = np.clip(resample_mono(mono, sr, TARGET_SAMPLE_RATE), -1.0, 1.0)
        return samples, float(len(samples)) / TARGET_SAMPLE_RATE
    except Exception as exc:
        errors.append(f"soundfile: {exc}")

    try:
        samples = _decode_with_pyav(data)
        return samples, float(len(samples)) / TARGET_SAMPLE_RATE
    except Exception as exc:
        errors.append(f"pyav: {exc}")

    try:
        samples = _decode_with_ffmpeg(data)
        return samples, float(len(samples)) / TARGET_SAMPLE_RATE
    except Exception as exc:
        errors.append(f"ffmpeg: {exc}")

    raise AudioDecodeError(
        f"Failed to decode audio ({'; '.join(errors)}).",
        error_code="DECODE_FAILED",
    )
