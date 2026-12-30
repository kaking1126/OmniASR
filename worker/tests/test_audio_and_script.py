from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from app.audio import (
    TARGET_SAMPLE_RATE,
    AudioDecodeError,
    decode_audio_bytes,
    float32_to_pcm_s16le_bytes,
    pcm_s16le_bytes_to_float32,
    resample_mono,
)
from app.script_norm import ScriptNormalizationError, normalize_script


def test_decode_wav_stereo_48k_resamples_to_16k_mono_float32() -> None:
    sr = 48000
    t = np.linspace(0.0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.stack([tone, tone], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")

    audio_f32, duration_sec = decode_audio_bytes(buf.getvalue(), filename="sample.wav")
    assert audio_f32.dtype == np.float32
    assert audio_f32.ndim == 1
    assert len(audio_f32) == pytest.approx(int(TARGET_SAMPLE_RATE * 0.5), abs=2)
    assert duration_sec == pytest.approx(0.5, abs=0.01)
    assert np.max(np.abs(audio_f32)) <= 1.0


def test_decode_empty_or_corrupt_bytes_raises_audio_decode_error() -> None:
    with pytest.raises(AudioDecodeError) as empty_exc:
        decode_audio_bytes(b"", filename="empty.wav")
    assert empty_exc.value.error_code == "EMPTY_AUDIO"

    with pytest.raises(AudioDecodeError) as corrupt_exc:
        decode_audio_bytes(b"not valid audio data at all", filename="bad.wav")
    assert corrupt_exc.value.error_code == "DECODE_FAILED"


def test_decode_raw_pcm_bytes() -> None:
    samples = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
    raw = float32_to_pcm_s16le_bytes(samples)
    audio_f32, duration_sec = decode_audio_bytes(raw, filename="clip.pcm")
    assert audio_f32.dtype == np.float32
    assert duration_sec == pytest.approx(0.1, abs=1e-4)
    assert np.allclose(audio_f32, samples, atol=1e-3)


def test_resample_mono_preserves_length_ratio() -> None:
    x = np.linspace(-1.0, 1.0, 32000, dtype=np.float32)
    y = resample_mono(x, 32000, 16000)
    assert y.dtype == np.float32
    assert len(y) == 16000


def test_pcm_s16le_roundtrip_and_odd_byte_length_error() -> None:
    samples = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    raw = float32_to_pcm_s16le_bytes(samples)
    out = pcm_s16le_bytes_to_float32(raw)
    assert out.dtype == np.float32
    assert np.allclose(out, samples, atol=1e-3)
    with pytest.raises(AudioDecodeError) as exc:
        pcm_s16le_bytes_to_float32(b"\x01\x02\x03")
    assert exc.value.error_code == "INVALID_PCM"


def test_normalize_script_raw_passthrough_and_missing_opencc_raises(monkeypatch) -> None:
    assert normalize_script("你好 hello", "raw") == "你好 hello"

    def _missing(cfg: str):
        raise ImportError("no opencc")

    monkeypatch.setattr("app.script_norm._load_opencc", _missing)
    with pytest.raises(ScriptNormalizationError) as exc:
        normalize_script("你好", "traditional")
    assert exc.value.error_code == "OPTIONAL_DEPENDENCY_MISSING"


def test_normalize_script_preserves_english_tokens_with_converter() -> None:
    class FakeConverter:
        def convert(self, s: str) -> str:
            return s.replace("天气", "天氣")

    result = normalize_script(
        "今日天气 good morning!",
        "traditional",
        converter_factory=lambda _cfg: FakeConverter(),
    )
    assert result == "今日天氣 good morning!"


def test_normalize_script_rejects_invalid_script() -> None:
    with pytest.raises(ScriptNormalizationError) as exc:
        normalize_script("你好", "pinyin")
    assert exc.value.error_code == "INVALID_SCRIPT"
