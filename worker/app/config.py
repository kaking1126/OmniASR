from __future__ import annotations

import json
import os
from pathlib import Path

import yaml

from app.schemas import EngineConfig, LanguageEntry, WorkerSettings
from app.script_norm import is_opencc_available

REPO_ROOT = Path(__file__).resolve().parents[2]


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


def _parse_origins(value: str | None) -> list[str]:
    if value is None or not value.strip():
        return ["*"]
    origins = [item.strip() for item in value.split(",") if item.strip()]
    return origins or ["*"]


def load_languages(path: Path) -> list[LanguageEntry]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_entries = data.get("languages", [])
    return [LanguageEntry.model_validate(entry) for entry in raw_entries]


def resolve_language_code(code: str, languages: list[LanguageEntry]) -> str | None:
    if not code:
        return None
    normalized = code.strip().lower()
    if not normalized:
        return None
    for entry in languages:
        if entry.code.lower() == normalized:
            return entry.code
        for alias in entry.aliases:
            if alias.lower() == normalized:
                return entry.code
    return None


def _default_engines_path() -> Path:
    env_path = os.getenv("ENGINES_PATH")
    if env_path:
        return Path(env_path)
    primary = REPO_ROOT / "config" / "engines.yaml"
    if primary.exists():
        return primary
    return REPO_ROOT / "config" / "engines.example.yaml"


def _resolve_engine_model_paths(
    engines: list[EngineConfig],
    models_dir: str | None,
) -> list[EngineConfig]:
    if not models_dir:
        return engines
    models_root = Path(models_dir)
    resolved: list[EngineConfig] = []
    for engine in engines:
        model_dir = engine.model_dir
        options = dict(engine.options)

        if model_dir:
            norm = model_dir.replace("\\", "/")
            if norm == "./models" or norm == "models":
                model_dir = str(models_root)
            elif norm.startswith("./models/"):
                model_dir = str(models_root / norm[len("./models/") :])
            elif norm.startswith("models/"):
                model_dir = str(models_root / norm[len("models/") :])
        else:
            candidate: Path | None = None
            if engine.type == "funasr-sensevoice":
                candidate = models_root / "funasr" / "SenseVoiceSmall"
            elif engine.type == "funasr-paraformer-native":
                candidate = models_root / "funasr" / "paraformer-zh-streaming"
            elif engine.type == "faster-whisper":
                model_size = engine.model_size or engine.model or "large-v3-turbo"
                candidate = models_root / "faster-whisper" / model_size
            if candidate is not None and candidate.exists():
                model_dir = str(candidate)

        if engine.type == "funasr-sensevoice":
            vad_candidate = models_root / "funasr" / "fsmn-vad"
            if vad_candidate.exists():
                current_vad = options.get("vad_model")
                if not current_vad or current_vad == "fsmn-vad":
                    options["vad_model"] = str(vad_candidate)
        elif engine.type == "funasr-paraformer-native":
            vad_candidate = models_root / "funasr" / "fsmn-vad"
            if vad_candidate.exists() and options.get("vad_model") == "fsmn-vad":
                options["vad_model"] = str(vad_candidate)

        resolved.append(engine.model_copy(update={"model_dir": model_dir, "options": options}))
    return resolved


def load_settings() -> tuple[WorkerSettings, list[LanguageEntry], list[EngineConfig]]:
    languages_path = Path(
        os.getenv("LANGUAGES_PATH", str(REPO_ROOT / "config" / "languages.json"))
    )
    engines_path = _default_engines_path()

    yaml_data: dict = {}
    if engines_path.exists():
        loaded = yaml.safe_load(engines_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            yaml_data = loaded

    raw_engines = [
        EngineConfig.model_validate(entry)
        for entry in yaml_data.get("engines", [])
    ]

    api_token_raw = os.getenv("WORKER_API_TOKEN")
    api_token = api_token_raw.strip() if api_token_raw and api_token_raw.strip() else None

    serve_dist_raw = os.getenv("SERVE_FRONTEND_DIST")
    serve_dist = (
        serve_dist_raw.strip() if serve_dist_raw and serve_dist_raw.strip() else None
    )

    models_dir_raw = os.getenv("MODELS_DIR")
    models_dir = (
        models_dir_raw.strip() if models_dir_raw and models_dir_raw.strip() else None
    )

    engines = _resolve_engine_model_paths(raw_engines, models_dir)

    default_engine = os.getenv("DEFAULT_ENGINE") or yaml_data.get("default_engine")

    settings = WorkerSettings(
        host=os.getenv("WORKER_HOST", "127.0.0.1"),
        port=_parse_int(os.getenv("WORKER_PORT"), 8000),
        api_token=api_token,
        cors_origins=_parse_origins(os.getenv("CORS_ORIGINS")),
        max_upload_mb=_parse_int(os.getenv("MAX_UPLOAD_MB"), 95),
        job_ttl_sec=_parse_int(os.getenv("JOB_TTL_SEC"), 900),
        max_loaded_heavy_models=_parse_int(
            os.getenv("MAX_LOADED_HEAVY_MODELS"),
            int(yaml_data.get("max_loaded_heavy_models", 1)),
        ),
        max_concurrent_ws=_parse_int(
            os.getenv("MAX_CONCURRENT_WS"),
            int(yaml_data.get("max_concurrent_ws", 1)),
        ),
        offline_mode=_parse_bool(os.getenv("OFFLINE_MODE"), False),
        serve_frontend_dist=serve_dist,
        models_dir=models_dir,
        languages_path=languages_path,
        engines_path=engines_path,
        default_engine=default_engine,
        opencc_available=is_opencc_available(),
    )

    languages = load_languages(languages_path)
    return settings, languages, engines


def apply_offline_env(settings: WorkerSettings) -> None:
    if settings.offline_mode:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["MODELSCOPE_OFFLINE"] = "1"
