from __future__ import annotations

import json
from pathlib import Path

from app.config import (
    REPO_ROOT,
    apply_offline_env,
    load_languages,
    load_settings,
    resolve_language_code,
)


def test_load_default_languages_enables_three_plus_auto() -> None:
    langs = load_languages(REPO_ROOT / "config" / "languages.json")
    enabled_codes = [lang.code for lang in langs if lang.enabled]
    assert enabled_codes == ["auto", "zh", "yue", "en"]
    disabled_codes = [lang.code for lang in langs if not lang.enabled]
    assert "ja" in disabled_codes
    assert "ko" in disabled_codes
    assert resolve_language_code("zh-HK", langs) == "yue"
    assert resolve_language_code("cmn", langs) == "zh"
    assert resolve_language_code("en-GB", langs) == "en"
    assert resolve_language_code("xx", langs) is None


def test_adding_fourth_language_via_json_requires_no_code_change(tmp_path: Path) -> None:
    p = tmp_path / "languages.json"
    p.write_text(
        json.dumps(
            {
                "version": 1,
                "languages": [
                    {"code": "auto", "label": "Auto", "nativeLabel": "Auto", "enabled": True},
                    {
                        "code": "fr",
                        "label": "French",
                        "nativeLabel": "Français",
                        "enabled": True,
                        "aliases": ["fr-FR"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    langs = load_languages(p)
    assert [lang.code for lang in langs if lang.enabled] == ["auto", "fr"]
    assert resolve_language_code("fr-FR", langs) == "fr"
    assert resolve_language_code("fr-fr", langs) == "fr"
    assert langs[1].native_label == "Français"


def test_load_settings_reads_env_and_engine_yaml(monkeypatch) -> None:
    monkeypatch.setenv("MAX_UPLOAD_MB", "95")
    monkeypatch.setenv("OFFLINE_MODE", "true")
    monkeypatch.setenv("CORS_ORIGINS", "https://demo.web.app,http://localhost:5173")
    settings, langs, engines = load_settings()
    assert settings.max_upload_mb == 95
    assert settings.offline_mode is True
    assert settings.max_loaded_heavy_models == 1
    assert settings.max_concurrent_ws == 1
    assert settings.cors_origins == ["https://demo.web.app", "http://localhost:5173"]
    assert any(lang.code == "yue" for lang in langs)
    assert any(engine.id == "funasr-sensevoice" for engine in engines)

    apply_offline_env(settings)
    import os

    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("MODELSCOPE_OFFLINE") == "1"


def test_load_settings_resolves_models_dir_for_staged_offline_weights(
    monkeypatch, tmp_path: Path
) -> None:
    sv_dir = tmp_path / "funasr" / "SenseVoiceSmall"
    vad_dir = tmp_path / "funasr" / "fsmn-vad"
    pf_dir = tmp_path / "funasr" / "paraformer-zh-streaming"
    fw_dir = tmp_path / "faster-whisper" / "large-v3-turbo"
    for d in (sv_dir, vad_dir, pf_dir, fw_dir):
        d.mkdir(parents=True)

    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    settings, _langs, engines = load_settings()
    by_id = {e.id: e for e in engines}

    assert settings.models_dir == str(tmp_path)
    assert by_id["tinyasr-python"].model_dir == str(tmp_path / "tinyasr")
    assert by_id["funasr-sensevoice"].model_dir == str(sv_dir)
    assert by_id["funasr-sensevoice"].options["vad_model"] == str(vad_dir)
    assert by_id["funasr-paraformer-native"].model_dir == str(pf_dir)
    assert by_id["faster-whisper"].model_dir == str(fw_dir)


def test_load_settings_keeps_null_model_dir_when_staged_dirs_absent(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    _settings, _langs, engines = load_settings()
    by_id = {e.id: e for e in engines}

    assert by_id["tinyasr-python"].model_dir == str(tmp_path / "tinyasr")
    assert by_id["funasr-sensevoice"].model_dir is None
    assert by_id["funasr-sensevoice"].options["vad_model"] == "fsmn-vad"
    assert by_id["funasr-paraformer-native"].model_dir is None
    assert by_id["faster-whisper"].model_dir is None
