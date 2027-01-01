from __future__ import annotations

import asyncio
import hmac
import json
import sys
import time
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.websockets import WebSocketDisconnect

from app.adapters.base import BaseASREngine
from app.audio import AudioDecodeError, TARGET_SAMPLE_RATE, decode_audio_bytes
from app.config import apply_offline_env, load_settings
from app.jobs import JobStore
from app.registry import (
    EngineBusyError,
    EngineNotFoundError,
    EngineRegistry,
    EngineUnavailableError,
    UnsupportedLanguageError,
)
from app.schemas import (
    ApiError,
    CapabilitiesResponse,
    EngineConfig,
    HealthResponse,
    LanguageEntry,
    WorkerSettings,
)
from app.script_norm import (
    VALID_SCRIPTS,
    ScriptNormalizationError,
    is_opencc_available,
    normalize_script,
)

_UPLOAD_CHUNK_BYTES = 64 * 1024


def _detect_device() -> str:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)):
            try:
                if cuda.is_available():
                    return "cuda"
            except Exception:
                pass
    return "cpu"


def _apply_cors_and_corp(
    request: Request,
    response: Response,
    cors_origins: list[str],
) -> Response:
    response.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    origin = request.headers.get("origin")
    if "*" in cors_origins:
        response.headers["Access-Control-Allow-Origin"] = "*"
    elif origin and origin in cors_origins:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Credentials"] = "true"
        response.headers["Vary"] = "Origin"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS, HEAD"
    response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type, Accept"
    response.headers["Access-Control-Expose-Headers"] = "*"
    return response


def _error_response(
    request: Request,
    status_code: int,
    error_code: str,
    message: str,
    cors_origins: list[str],
) -> JSONResponse:
    resp = JSONResponse(
        status_code=status_code,
        content=ApiError(error_code=error_code, message=message).model_dump(),
    )
    _apply_cors_and_corp(request, resp, cors_origins)
    return resp


def _verify_token(expected: str | None, provided: str | None) -> bool:
    if not expected:
        return True
    if not provided:
        return False
    return hmac.compare_digest(provided, expected)


def _extract_bearer_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return None
    return auth[7:].strip() or None


def create_app(
    settings: WorkerSettings | None = None,
    languages: list[LanguageEntry] | None = None,
    configs: list[EngineConfig] | None = None,
    adapter_factories: dict[str, Callable[[EngineConfig], BaseASREngine]] | None = None,
) -> FastAPI:
    if settings is None or languages is None or configs is None:
        loaded_settings, loaded_languages, loaded_configs = load_settings()
        settings = settings or loaded_settings
        languages = languages if languages is not None else loaded_languages
        configs = configs if configs is not None else loaded_configs

    apply_offline_env(settings)
    registry = EngineRegistry(
        settings=settings,
        languages=languages,
        configs=configs,
        adapter_factories=adapter_factories,
    )
    job_store = JobStore(ttl_sec=settings.job_ttl_sec)
    bg_tasks: set[asyncio.Task] = set()

    app = FastAPI(title="OmniASR Worker", version="0.1.0")
    app.state.settings = settings
    app.state.registry = registry
    app.state.job_store = job_store
    app.state.bg_tasks = bg_tasks

    cors_origins = list(settings.cors_origins)

    @app.middleware("http")
    async def cors_corp_and_auth_middleware(request: Request, call_next):
        path = request.url.path
        is_api = path == "/api" or path.startswith("/api/")
        if is_api and request.method == "OPTIONS":
            preflight = Response(status_code=204)
            return _apply_cors_and_corp(request, preflight, cors_origins)

        if is_api and path != "/api/health" and settings.api_token:
            token = _extract_bearer_token(request)
            if not _verify_token(settings.api_token, token):
                return _error_response(
                    request,
                    status_code=401,
                    error_code="UNAUTHORIZED",
                    message="Valid Bearer token required.",
                    cors_origins=cors_origins,
                )

        response = await call_next(request)
        if is_api:
            _apply_cors_and_corp(request, response, cors_origins)
        elif settings.serve_frontend_dist:
            response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
            response.headers["Cross-Origin-Embedder-Policy"] = "credentialless"
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        detail = exc.detail
        if isinstance(detail, dict):
            code = str(detail.get("error_code", f"HTTP_{exc.status_code}"))
            message = str(detail.get("message", detail))
        else:
            code = f"HTTP_{exc.status_code}"
            message = str(detail)
        return _error_response(request, exc.status_code, code, message, cors_origins)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ):
        return _error_response(
            request,
            status_code=422,
            error_code="VALIDATION_ERROR",
            message=str(exc),
            cors_origins=cors_origins,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        return _error_response(
            request,
            status_code=500,
            error_code="INTERNAL_ERROR",
            message="Internal server error.",
            cors_origins=cors_origins,
        )

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            mode="worker",
            offline=settings.offline_mode,
            device=_detect_device(),
            opencc_available=is_opencc_available(),
        )

    @app.get(
        "/api/capabilities",
        response_model=CapabilitiesResponse,
        response_model_by_alias=True,
    )
    async def capabilities() -> CapabilitiesResponse:
        caps = registry.list_capabilities()
        default_engine = settings.default_engine
        if default_engine and not any(c.id == default_engine for c in caps):
            default_engine = caps[0].id if caps else None
        elif not default_engine and caps:
            default_engine = caps[0].id
        return CapabilitiesResponse(
            default_engine=default_engine,
            languages=languages,
            engines=caps,
            opencc_available=is_opencc_available(),
            max_upload_mb=settings.max_upload_mb,
        )

    async def _run_transcription_job(
        job_id: str,
        raw_bytes: bytes,
        filename: str,
        engine_id: str,
        canonical_lang: str,
        itn: bool,
        script_mode: str,
    ) -> None:
        job_store.set_processing(job_id)
        started = time.perf_counter()
        try:
            audio_f32, duration_sec = await asyncio.to_thread(
                decode_audio_bytes, raw_bytes, filename
            )
            async with registry.acquire_engine_lock(engine_id) as eng:
                result = await asyncio.to_thread(
                    eng.transcribe_file, audio_f32, canonical_lang, itn
                )
            text_out = normalize_script(result.text, script_mode)
            segments_out = [
                seg.model_copy(update={"text": normalize_script(seg.text, script_mode)})
                for seg in result.segments
            ]
            processing_sec = round(time.perf_counter() - started, 3)
            result = result.model_copy(
                update={
                    "duration_sec": (
                        round(duration_sec, 3)
                        if result.duration_sec is None
                        else result.duration_sec
                    ),
                    "processing_sec": (
                        processing_sec
                        if result.processing_sec is None
                        else result.processing_sec
                    ),
                }
            )
            job_store.set_completed(
                job_id,
                result,
                text_override=text_out,
                segments_override=segments_out,
            )
        except (
            AudioDecodeError,
            EngineBusyError,
            EngineUnavailableError,
            ScriptNormalizationError,
        ) as exc:
            job_store.set_failed(job_id, exc.error_code, str(exc))
        except Exception as exc:
            job_store.set_failed(job_id, "TRANSCRIPTION_FAILED", str(exc))

    @app.post("/api/transcribe", status_code=202)
    async def submit_transcribe(
        request: Request,
        file: UploadFile = File(...),
        engine: str = Form(...),
        language: str = Form("auto"),
        itn: bool = Form(True),
        script: str = Form("raw"),
    ):
        script_mode = (script or "raw").strip().lower()
        if script_mode not in VALID_SCRIPTS:
            return _error_response(
                request,
                status_code=400,
                error_code="INVALID_SCRIPT",
                message=f"Unsupported script '{script}'.",
                cors_origins=cors_origins,
            )
        if script_mode != "raw" and not is_opencc_available():
            return _error_response(
                request,
                status_code=400,
                error_code="OPTIONAL_DEPENDENCY_MISSING",
                message="OpenCC is not installed; install worker/requirements-opencc.txt.",
                cors_origins=cors_origins,
            )

        try:
            eng = registry.get_engine(engine)
            cap = eng.describe()
            if not cap.available:
                raise EngineUnavailableError(
                    cap.reason or f"Engine '{engine}' is unavailable."
                )
            if not cap.supports_file:
                return _error_response(
                    request,
                    status_code=400,
                    error_code="UNSUPPORTED_OPERATION",
                    message=f"Engine '{engine}' does not support file transcription.",
                    cors_origins=cors_origins,
                )
            canonical_lang = registry.validate_language(eng, language)
        except EngineNotFoundError as exc:
            return _error_response(request, 404, exc.error_code, str(exc), cors_origins)
        except EngineUnavailableError as exc:
            return _error_response(request, 503, exc.error_code, str(exc), cors_origins)
        except UnsupportedLanguageError as exc:
            return _error_response(request, 400, exc.error_code, str(exc), cors_origins)

        max_bytes = max(1, int(settings.max_upload_mb)) * 1024 * 1024
        buf = bytearray()
        while True:
            chunk = await file.read(_UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                return _error_response(
                    request,
                    status_code=413,
                    error_code="FILE_TOO_LARGE",
                    message=f"File exceeds {settings.max_upload_mb} MB limit.",
                    cors_origins=cors_origins,
                )
        await file.close()

        job_id = job_store.create_job(engine=engine, language_requested=canonical_lang)
        task = asyncio.create_task(
            _run_transcription_job(
                job_id=job_id,
                raw_bytes=bytes(buf),
                filename=file.filename or "",
                engine_id=engine,
                canonical_lang=canonical_lang,
                itn=itn,
                script_mode=script_mode,
            )
        )
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)

        return {"success": True, "job_id": job_id, "status": "queued"}

    @app.get("/api/transcribe/{job_id}")
    async def get_transcribe_job(request: Request, job_id: str):
        status = job_store.get_job(job_id)
        if status is None:
            return _error_response(
                request,
                status_code=404,
                error_code="JOB_NOT_FOUND",
                message=f"Job '{job_id}' not found or expired.",
                cors_origins=cors_origins,
            )
        return status.model_dump(exclude_none=True)

    @app.websocket("/ws/realtime")
    async def ws_realtime(websocket: WebSocket) -> None:
        token = websocket.query_params.get("token")
        if not _verify_token(settings.api_token, token):
            await websocket.close(code=1008, reason="Unauthorized")
            return

        await websocket.accept()

        async def _send_error(error_code: str, message: str, close_code: int = 1003) -> None:
            try:
                await websocket.send_json(
                    {
                        "type": "error",
                        "error_code": error_code,
                        "message": message,
                    }
                )
                await websocket.close(code=close_code)
            except Exception:
                pass

        try:
            async with registry.acquire_ws_slot():
                init_msg = await websocket.receive()
                if init_msg.get("type") == "websocket.disconnect":
                    return
                if init_msg.get("bytes") is not None:
                    await _send_error(
                        "PROTOCOL_ERROR",
                        "Expected JSON 'start' message before binary audio.",
                    )
                    return

                raw_text = init_msg.get("text")
                if not raw_text:
                    await _send_error("PROTOCOL_ERROR", "Missing 'start' message.")
                    return

                try:
                    start = json.loads(raw_text)
                except json.JSONDecodeError:
                    await _send_error("PROTOCOL_ERROR", "Invalid JSON in 'start' message.")
                    return

                if not isinstance(start, dict) or start.get("type") != "start":
                    await _send_error(
                        "PROTOCOL_ERROR",
                        "First message must have type='start'.",
                    )
                    return

                sample_rate = start.get("sample_rate", TARGET_SAMPLE_RATE)
                audio_format = start.get("format", "pcm_s16le")
                if sample_rate != TARGET_SAMPLE_RATE or audio_format != "pcm_s16le":
                    await _send_error(
                        "UNSUPPORTED_FORMAT",
                        f"Only {TARGET_SAMPLE_RATE} Hz pcm_s16le is supported.",
                    )
                    return

                script_mode = str(start.get("script", "raw") or "raw").strip().lower()
                if script_mode not in VALID_SCRIPTS:
                    await _send_error("INVALID_SCRIPT", f"Unsupported script '{script_mode}'.")
                    return
                if script_mode != "raw" and not is_opencc_available():
                    await _send_error(
                        "OPTIONAL_DEPENDENCY_MISSING",
                        "OpenCC is not installed; install worker/requirements-opencc.txt.",
                    )
                    return

                engine_id = start.get("engine")
                language = str(start.get("language", "auto"))
                itn = bool(start.get("itn", True))
                if not engine_id or not isinstance(engine_id, str):
                    await _send_error("PROTOCOL_ERROR", "Missing 'engine' field in start message.")
                    return

                try:
                    eng = registry.get_engine(engine_id)
                    cap = eng.describe()
                    if not cap.available:
                        raise EngineUnavailableError(
                            cap.reason or f"Engine '{engine_id}' is unavailable."
                        )
                    if not cap.supports_realtime:
                        await _send_error(
                            "UNSUPPORTED_OPERATION",
                            f"Engine '{engine_id}' does not support realtime streaming.",
                        )
                        return
                    canonical_lang = registry.validate_language(eng, language)
                except (
                    EngineNotFoundError,
                    EngineUnavailableError,
                    UnsupportedLanguageError,
                ) as exc:
                    await _send_error(exc.error_code, str(exc))
                    return

                session = None
                try:
                    if not eng.loaded and start.get("supports_loading"):
                        await websocket.send_json(
                            {
                                "type": "loading",
                                "engine": engine_id,
                                "message": (
                                    f"Loading '{eng.config.name}' weights "
                                    "(first run downloads model files and may take 1–4 min)…"
                                ),
                            }
                        )
                    async with registry.acquire_engine_lock(engine_id) as loaded_engine:
                        session = await loaded_engine.create_stream_session(
                            canonical_lang, itn
                        )
                        await websocket.send_json(
                            {
                                "type": "ready",
                                "engine": engine_id,
                                "realtime_mode": loaded_engine.describe().realtime_mode,
                            }
                        )

                        while True:
                            msg = await websocket.receive()
                            if msg.get("type") == "websocket.disconnect":
                                break

                            chunk = msg.get("bytes")
                            if chunk is not None:
                                if len(chunk) % 2 != 0:
                                    await _send_error(
                                        "INVALID_PCM",
                                        "PCM S16LE byte length must be even.",
                                    )
                                    return
                                events = await session.push_audio(chunk)
                                for event in events:
                                    payload = event.model_dump(exclude_none=True)
                                    if event.text and event.type in ("partial", "final"):
                                        payload["text"] = normalize_script(
                                            event.text, script_mode
                                        )
                                    await websocket.send_json(payload)
                                continue

                            text_frame = msg.get("text")
                            if text_frame is not None:
                                try:
                                    ctrl = json.loads(text_frame)
                                except json.JSONDecodeError:
                                    await _send_error(
                                        "PROTOCOL_ERROR",
                                        "Invalid JSON control frame.",
                                    )
                                    return
                                if isinstance(ctrl, dict) and ctrl.get("type") == "stop":
                                    events = await session.finish()
                                    for event in events:
                                        payload = event.model_dump(exclude_none=True)
                                        if event.text and event.type in ("partial", "final"):
                                            payload["text"] = normalize_script(
                                                event.text, script_mode
                                            )
                                        await websocket.send_json(payload)
                                    await websocket.send_json({"type": "done"})
                                    await websocket.close(code=1000)
                                    return
                                await _send_error(
                                    "PROTOCOL_ERROR",
                                    "Unsupported control message; expected type='stop'.",
                                )
                                return
                except EngineBusyError as exc:
                    await _send_error(exc.error_code, str(exc), close_code=1013)
                except ScriptNormalizationError as exc:
                    await _send_error(exc.error_code, str(exc))
                except WebSocketDisconnect:
                    return
                finally:
                    if session is not None:
                        try:
                            await session.close()
                        except Exception:
                            pass
        except EngineBusyError as exc:
            await _send_error(exc.error_code, str(exc), close_code=1013)
        except WebSocketDisconnect:
            return

    if settings.serve_frontend_dist:
        dist_dir = Path(settings.serve_frontend_dist).resolve()

        @app.get("/{full_path:path}")
        async def serve_spa(request: Request, full_path: str):
            if full_path.startswith("api/") or full_path == "api" or full_path.startswith("ws/"):
                return _error_response(
                    request,
                    status_code=404,
                    error_code="NOT_FOUND",
                    message=f"Endpoint '/{full_path}' not found.",
                    cors_origins=cors_origins,
                )
            if full_path:
                candidate = (dist_dir / full_path).resolve()
                if candidate.is_relative_to(dist_dir) and candidate.is_file():
                    return FileResponse(candidate)
            index_file = dist_dir / "index.html"
            if index_file.is_file():
                return FileResponse(index_file)
            return _error_response(
                request,
                status_code=404,
                error_code="FRONTEND_NOT_BUILT",
                message="frontend/dist/index.html not found.",
                cors_origins=cors_origins,
            )

    return app


app = create_app()
