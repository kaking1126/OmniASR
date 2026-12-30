# OmniASR Multilingual Pluggable Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `OmniASR` in a new standalone workspace (`C:\Users\kakin\source\repos\OmniASR`) delivering a zero-cost online speech-to-text demo (Firebase Hosting + in-browser TinyASR WASM) connected to a pluggable Python FastAPI multi-model ASR worker (FunASR SenseVoiceSmall, FunASR Paraformer native & Docker WS proxy, Faster-Whisper, TinyASR Python, OpenAI-compatible HTTP) with extensible multilingual support (`auto`, `zh`, `yue`, `en`) and full offline Linux LAN production packaging.

**Architecture:** Decoupled static React + Vite SPA communicating via one unified REST (async job submit/poll) + WebSocket (low-latency PCM streaming) contract to a Python FastAPI worker, plus an in-browser TinyASR WebAssembly worker for always-on \$0 demo fallback without Google Cloud Speech APIs. Both the frontend and worker consume a single canonical `config/languages.json` registry so UI dropdowns filter dynamically by active engine capabilities, and the same FastAPI worker serves `frontend/dist` directly for air-gapped Linux production behind optional Caddy local TLS.

**Tech Stack:** React 19 + Vite 6 + Vitest + Web Audio (`AudioWorklet` w/ `ScriptProcessorNode` fallback), TinyASR WASM (Apache-2.0, `dkaraush/tinyasr`), Python 3.10–3.12 (ML/Docker/Colab; core tests compatible with Python 3.14) + FastAPI + Uvicorn + Pydantic v2 + WebSockets + Pytest + `httpx`, optional FunASR / `faster-whisper` / `tinyasr` / `opencc-python-reimplemented`, Firebase Hosting, Google Colab + `cloudflared`, Docker + Caddy.

**Spec:** [2026-12-31-multilingual-asr-demo-design.md](../specs/2026-12-31-multilingual-asr-demo-design.md) *(copied from `FunASR/docs/superpowers/specs/` into this standalone workspace; update header status to `Approved` in Task 1)*

## Global Constraints

- Workspace root is `C:\Users\kakin\source\repos\OmniASR` (completely excluded from `C:\Users\kakin\source\repos\FunASR`; leave `FunASR` untouched).
- Initialize a standalone Git repository inside `OmniASR` (`git init`) and commit per task.
- Zero Google Cloud Speech-to-Text (`Chirp`) or paid cloud ASR API calls anywhere.
- No hardcoded language code/label lists in React components; single source of truth is `config/languages.json`.
- Initial enabled languages: `auto`, `zh` (Putonghua), `yue` (Cantonese), `en` (English); `ja` and `ko` present with `enabled: false`.
- `faster-whisper` MUST advertise `yue` only when `model_size` contains `large-v3` (e.g., `large-v3` or `large-v3-turbo`).
- `tinyasr` PyPI dependency lives only in `worker/requirements-tinyasr.txt` with `sys_platform != 'win32'` marker so Windows dev installs never fail.
- Upload cap: `MAX_UPLOAD_MB` default `95` MB on worker (below Cloudflare Quick Tunnel's `100 MB` limit), `25 MB` / `10 min` in browser TinyASR mode.
- File transcription on worker uses async job submit (`POST /api/transcribe` -> `202 Accepted` + `job_id`) and poll (`GET /api/transcribe/{job_id}`) with `15 min` default TTL (immune to Cloudflare's `100 s` HTTP 524 timeout).
- Real-time WS endpoint `/ws/realtime` uses 16 kHz mono Int16 PCM (`pcm_s16le`) chunks (~100–200 ms) and reports `realtime_mode` as `"native-streaming"`, `"2pass"`, or `"vad-chunked"`.
- Heavy-model VRAM eviction default: `max_loaded_heavy_models: 1`; concurrent WS cap default: `max_concurrent_ws: 1`; per-engine async inference lock.
- Chinese script output defaults to `"raw"`; optional `"traditional"` / `"simplified"` uses `opencc-python-reimplemented` when installed.
- All worker HTTP responses (including errors) include CORS headers + `Cross-Origin-Resource-Policy: cross-origin` to coexist with Firebase Hosting's `COOP: same-origin` / `COEP: credentialless`.
- Auth via `WORKER_API_TOKEN` (Bearer header on HTTP, `?token=` query param on WS); disabled by default in offline localhost mode; UI stores token in `sessionStorage` only.
- On Windows dev host (`Python 3.14.0`, `Node v22.21.0`, `FFmpeg 8.0.1`), wrap one-shot shell commands with `cmd /c` where needed; core worker tests must pass without ML extras installed.
- Do NOT claim TinyASR WASM packs are self-hosted in `firebase deploy` by default — default to configurable `VITE_TINYASR_ASSET_BASE` pointing to Hugging Face CDN (`https://huggingface.co/TelegramMessenger/TinyASR/resolve/main`) with Cache API/IndexedDB caching and local override for offline mode.

## Review Focus

1. **CORS & CORP headers missing on error responses (`401`, `413`, `422`, `500`):** Under `COEP: credentialless` / isolated pages, browser masks error bodies as opaque network errors unless CORS + `Cross-Origin-Resource-Policy: cross-origin` are attached on exception paths too — pinned by test in Task 4.
2. **Malformed or out-of-order WebSocket messages (binary before `start`, odd-length PCM bytes, unknown engine, unsupported language):** Must emit structured `{ "type": "error", "error_code": ... }` and release the WS slot cleanly rather than crashing or leaking concurrency count — pinned by test in Task 4.
3. **Heavy-model eviction colliding with an active job or WS stream:** Switching engines while another heavy engine has an active inference lock must NOT unload the in-use model (return `BUSY` or skip evicting active engine) — pinned by test in Task 3.
4. **TinyASR `auto` mode detecting an uncached or disabled/unsupported language:** Must surface a clear download prompt or language-selection fallback message instead of hanging silently or fetching an unconfigured `.tzf.gz` URL — pinned by test in Task 7.
5. **Script normalization (`traditional` / `simplified`) when `opencc` is missing or input contains mixed English/punctuation:** Must return explicit `OPTIONAL_DEPENDENCY_MISSING` when requested without OpenCC, pass `"raw"` through untouched, and preserve English tokens when OpenCC converts — pinned by test in Task 2.

---

## File Structure

- `config/languages.json` — canonical BCP-47 language registry shared by frontend and worker.
- `config/engines.example.yaml` — engine catalog, default model sizes, offline local paths, VRAM/concurrency settings.
- `worker/requirements-{core,tinyasr,funasr,whisper,opencc,dev}.txt` — split dependency manifests.
- `worker/app/{config.py,schemas.py}` — YAML/JSON/env loader + Pydantic v2 models for health, capabilities, jobs, WS messages.
- `worker/app/{audio.py,script_norm.py}` — audio decoding/resampling to 16 kHz mono float32/int16 + optional OpenCC wrapper.
- `worker/app/adapters/{base.py,funasr_sensevoice.py,funasr_paraformer_native.py,funasr_paraformer_ws.py,faster_whisper_adapter.py,tinyasr_adapter.py,openai_compat_adapter.py}` — pluggable engine implementations.
- `worker/app/{registry.py,jobs.py,main.py}` — lazy loading, heavy-model LRU eviction, WS semaphore, async job queue, FastAPI routes & optional static `frontend/dist` mount.
- `worker/tests/test_*.py` — contract & mocked unit tests for every layer.
- `frontend/src/config/languages.js` — loads shared `languages.json` via Vite alias/config.
- `frontend/src/engines/{types.js,remoteWorker.js,tinyasrWasm.js}` — unified browser engine clients.
- `frontend/public/{pcm-worklet.js,tinyasr/}` — AudioWorklet processor + TinyASR WASM loader/worker bridge + model pack registry.
- `frontend/src/components/{HeaderBar.jsx,LanguageSelect.jsx,ServerSettingsDrawer.jsx,FileTranscription.jsx,RealtimeTranscription.jsx,WaveformVisualizer.jsx}` — focused UI components.
- `frontend/src/{App.jsx,App.css,index.css,main.jsx}` — app shell and dark glassmorphism styling.
- `frontend/src/__tests__/*.test.{js,jsx}` — Vitest unit tests + Playwright smoke script.
- `firebase.json`, `.firebaserc.example`, `notebooks/colab_asr_worker.ipynb` — free online demo deployment.
- `worker/Dockerfile`, `deploy/offline/{docker-compose.yml,Caddyfile}`, `scripts/{download_models.py,start_offline.sh,start_offline.ps1}`, `README.md` — air-gapped Linux + LAN TLS production packaging.

---

### Task 1: Project Scaffold, Shared Language Registry & Worker Config/Schemas

**Files:**
- Modify: `docs/superpowers/specs/2026-12-31-multilingual-asr-demo-design.md` (set Status to `Approved` and Target Workspace to `C:\Users\kakin\source\repos\OmniASR`)
- Create: `.gitignore`
- Create: `config/languages.json`
- Create: `config/engines.example.yaml`
- Create: `worker/requirements-core.txt`
- Create: `worker/requirements-tinyasr.txt`
- Create: `worker/requirements-funasr.txt`
- Create: `worker/requirements-whisper.txt`
- Create: `worker/requirements-opencc.txt`
- Create: `worker/requirements-dev.txt`
- Create: `worker/pyproject.toml`
- Create: `worker/app/__init__.py`
- Create: `worker/app/config.py`
- Create: `worker/app/schemas.py`
- Test: `worker/tests/test_config_schemas.py`

**Interfaces:**
- Produces:
  - `config/languages.json` schema: `{"version": 1, "languages": [{"code": str, "label": str, "nativeLabel": str, "enabled": bool, "aliases": list[str]}]}`
  - `LanguageEntry(code, label, native_label, enabled, aliases)` (Pydantic model, accepts `nativeLabel` alias)
  - `EngineConfig(id, type, name, family, enabled, heavy, device, model, model_size, ws_url, base_url, api_key_env, model_dir, languages, preload, options)`
  - `WorkerSettings(host, port, api_token, cors_origins, max_upload_mb, job_ttl_sec, max_loaded_heavy_models, max_concurrent_ws, offline_mode, serve_frontend_dist, models_dir, languages_path, engines_path, opencc_available)`
  - `load_languages(path: Path) -> list[LanguageEntry]`
  - `resolve_language_code(code: str, languages: list[LanguageEntry]) -> str | None`
  - `load_settings() -> tuple[WorkerSettings, list[LanguageEntry], list[EngineConfig]]`
  - `EngineCapability`, `TranscriptionSegment`, `TranscriptionResult`, `JobStatusResponse`, `ApiError` Pydantic models.

- [ ] **Step 1: Initialize Git repo & update spec header**

Run: `git init C:\Users\kakin\source\repos\OmniASR` and update `Status:` line in `docs/superpowers/specs/2026-12-31-multilingual-asr-demo-design.md` to `Approved` with `Target Workspace: C:\Users\kakin\source\repos\OmniASR`.
Expected: `.git` created inside `OmniASR`, spec header updated.

- [ ] **Step 2: Create `.gitignore`, `config/languages.json`, `config/engines.example.yaml`, and split `worker/requirements-*.txt`**

Include:
- `config/languages.json` with `auto`, `zh`, `yue`, `en` (`enabled: true`) and `ja`, `ko` (`enabled: false`), aliases matching spec (`cmn`/`zh-CN`, `zh-HK`/`zh-yue`, `en-US`/`en-GB`).
- `config/engines.example.yaml` defining `funasr-sensevoice`, `funasr-paraformer-native`, `funasr-paraformer-ws`, `faster-whisper` (`model_size: "large-v3-turbo"`), `tinyasr-python`, `openai-compat` (`enabled: false` by default).
- `worker/requirements-tinyasr.txt` containing `tinyasr; sys_platform != "win32"`.
- `worker/requirements-core.txt`: `fastapi`, `uvicorn[standard]`, `pydantic>=2`, `pyyaml`, `python-multipart`, `numpy`, `soundfile`, `websockets`, `httpx`, `av` (PyAV fallback for mp3/m4a/webm when ffmpeg binary missing).
- `worker/requirements-dev.txt`: `pytest`, `pytest-asyncio`, `httpx`.
- `.gitignore` ignoring `.venv/`, `node_modules/`, `dist/`, `models/`, `__pycache__/`, `.pytest_cache/`, `.env`, `*.tzf.gz`, `*.bin.gz`.

- [ ] **Step 3: Write the failing test in `worker/tests/test_config_schemas.py`**

```python
def test_load_default_languages_enables_three_plus_auto(tmp_path):
    langs = load_languages(REPO_ROOT / "config" / "languages.json")
    enabled_codes = [l.code for l in langs if l.enabled]
    assert enabled_codes == ["auto", "zh", "yue", "en"]
    assert resolve_language_code("zh-HK", langs) == "yue"
    assert resolve_language_code("cmn", langs) == "zh"
    assert resolve_language_code("xx", langs) is None

def test_adding_fourth_language_via_json_requires_no_code_change(tmp_path):
    p = tmp_path / "languages.json"
    p.write_text(json.dumps({
        "version": 1,
        "languages": [
            {"code": "auto", "label": "Auto", "nativeLabel": "Auto", "enabled": True},
            {"code": "fr", "label": "French", "nativeLabel": "Français", "enabled": True, "aliases": ["fr-FR"]},
        ],
    }), encoding="utf-8")
    langs = load_languages(p)
    assert [l.code for l in langs if l.enabled] == ["auto", "fr"]
    assert resolve_language_code("fr-FR", langs) == "fr"

def test_load_settings_reads_env_and_engine_yaml(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "95")
    monkeypatch.setenv("OFFLINE_MODE", "true")
    settings, langs, engines = load_settings()
    assert settings.max_upload_mb == 95
    assert settings.offline_mode is True
    assert settings.max_loaded_heavy_models == 1
    assert settings.max_concurrent_ws == 1
    assert any(e.id == "funasr-sensevoice" for e in engines)
```

- [ ] **Step 4: Run test to verify it fails**

Run: `cmd /c "python -m venv worker\.venv && worker\.venv\Scripts\pip install -r worker\requirements-core.txt -r worker\requirements-dev.txt && worker\.venv\Scripts\pytest worker\tests\test_config_schemas.py -v"`
Expected: FAIL (`ModuleNotFoundError: No module named 'app.config'`).

- [ ] **Step 5: Implement `worker/app/schemas.py`, `worker/app/config.py`, and `worker/pyproject.toml`**

Implement Pydantic v2 models matching the exact field names in Interfaces and spec Section 5.2–5.3 (`EngineCapability` includes `id`, `name`, `family`, `status`, `available`, `reason`, `supports_file`, `supports_realtime`, `realtime_mode`, `languages`, `loaded`, `heavy`). Set `HF_HUB_OFFLINE=1` and `MODELSCOPE_OFFLINE=1` helper inside `apply_offline_env(settings)` when `settings.offline_mode` is `True`.

- [ ] **Step 6: Run test to verify it passes**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_config_schemas.py -v"`
Expected: PASS (3 passed).

- [ ] **Step 7: Commit**

Run: `cmd /c "git add .gitignore docs config worker/pyproject.toml worker/requirements-*.txt worker/app worker/tests && git commit -m \"chore: scaffold OmniASR workspace, language registry, and worker schemas\""`

---

### Task 2: Audio Decoding/Resampling & Optional OpenCC Script Normalization

**Files:**
- Create: `worker/app/audio.py`
- Create: `worker/app/script_norm.py`
- Test: `worker/tests/test_audio_and_script.py`

**Interfaces:**
- Consumes: nothing beyond `numpy`, `soundfile`, `av` (optional subprocess `ffmpeg` fallback), optional `opencc`.
- Produces:
  - `TARGET_SAMPLE_RATE = 16000`
  - `AudioDecodeError(Exception)` with `.error_code`
  - `decode_audio_bytes(data: bytes, filename: str = "") -> tuple[np.ndarray, float]` (returns 16 kHz mono `float32` in `[-1.0, 1.0]` and `duration_sec`)
  - `pcm_s16le_bytes_to_float32(data: bytes) -> np.ndarray` (raises `AudioDecodeError("INVALID_PCM")` if `len(data) % 2 != 0`)
  - `float32_to_pcm_s16le_bytes(samples: np.ndarray) -> bytes`
  - `resample_mono(samples: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray`
  - `is_opencc_available() -> bool`
  - `ScriptNormalizationError(Exception)` with `.error_code = "OPTIONAL_DEPENDENCY_MISSING"`
  - `normalize_script(text: str, script: str, converter_factory=None) -> str` (`script` in `{"raw", "traditional", "simplified"}`)

- [ ] **Step 1: Write the failing tests in `worker/tests/test_audio_and_script.py`**

```python
def test_decode_wav_stereo_48k_resamples_to_16k_mono_float32(): ...
def test_decode_empty_or_corrupt_bytes_raises_audio_decode_error(): ...
def test_pcm_s16le_roundtrip_and_odd_byte_length_error():
    samples = np.array([0.0, 0.5, -0.5], dtype=np.float32)
    raw = float32_to_pcm_s16le_bytes(samples)
    out = pcm_s16le_bytes_to_float32(raw)
    assert out.dtype == np.float32
    assert np.allclose(out, samples, atol=1e-3)
    with pytest.raises(AudioDecodeError) as exc:
        pcm_s16le_bytes_to_float32(b"\x01\x02\x03")
    assert exc.value.error_code == "INVALID_PCM"

def test_normalize_script_raw_passthrough_and_missing_opencc_raises(monkeypatch):
    assert normalize_script("你好 hello", "raw") == "你好 hello"
    monkeypatch.setattr("app.script_norm._load_opencc", lambda cfg: (_ for _ in ()).throw(ImportError("no opencc")))
    with pytest.raises(ScriptNormalizationError) as exc:
        normalize_script("你好", "traditional")
    assert exc.value.error_code == "OPTIONAL_DEPENDENCY_MISSING"

def test_normalize_script_preserves_english_tokens_with_converter():
    class FakeConverter:
        def convert(self, s): return s.replace("天气", "天氣")
    assert normalize_script("今日天气 good morning", "traditional", converter_factory=lambda _: FakeConverter()) == "今日天氣 good morning"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_audio_and_script.py -v"`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `worker/app/audio.py` and `worker/app/script_norm.py`**

`decode_audio_bytes` tries `soundfile` first (handles `wav`/`flac`/`ogg`), falls back to PyAV (`av`) or raw PCM when `.pcm`, then subprocess `ffmpeg` if present; raises `AudioDecodeError("EMPTY_AUDIO" | "DECODE_FAILED")` on failure. `normalize_script` maps `"traditional"` → `"s2hk"` (or `"s2t"`), `"simplified"` → `"t2s"`; validates `script` in `{"raw", "traditional", "simplified"}`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_audio_and_script.py -v"`
Expected: PASS.

- [ ] **Step 5: Commit**

Run: `cmd /c "git add worker/app/audio.py worker/app/script_norm.py worker/tests/test_audio_and_script.py && git commit -m \"feat(worker): add 16kHz audio decoding and optional OpenCC script normalization\""`

---

### Task 3: Engine Adapter ABC, Registry (Lazy Load, Safe VRAM Eviction & Locks) & Async Job Store

**Files:**
- Create: `worker/app/adapters/__init__.py`
- Create: `worker/app/adapters/base.py`
- Create: `worker/app/registry.py`
- Create: `worker/app/jobs.py`
- Test: `worker/tests/test_registry_and_jobs.py`

**Interfaces:**
- Consumes: `EngineConfig`, `EngineCapability`, `TranscriptionResult`, `WorkerSettings` from Task 1.
- Produces:
  - `StreamEvent(type: Literal["partial", "final", "error", "done"], text: str = "", language: str | None = None, start: float | None = None, end: float | None = None, error_code: str | None = None, message: str | None = None)`
  - `StreamSession` ABC: `async def push_audio(self, pcm_s16le: bytes) -> list[StreamEvent]`, `async def finish(self) -> list[StreamEvent]`, `async def close(self) -> None`
  - `BaseASREngine` ABC: `config`, `heavy: bool`, `loaded: bool`, `describe() -> EngineCapability`, `def load(self) -> None`, `def unload(self) -> None`, `def transcribe_file(self, audio_f32: np.ndarray, language: str, itn: bool) -> TranscriptionResult`, `async def create_stream_session(self, language: str, itn: bool) -> StreamSession`
  - `EngineBusyError(Exception)` (`error_code = "BUSY"`), `EngineUnavailableError(Exception)`, `UnsupportedLanguageError(Exception)`
  - `EngineRegistry(settings: WorkerSettings, languages: list[LanguageEntry], configs: list[EngineConfig], adapter_factories: dict[str, Callable])`:
    - `list_capabilities() -> list[EngineCapability]`
    - `get_engine(engine_id: str) -> BaseASREngine`
    - `validate_language(engine: BaseASREngine, requested: str) -> str`
    - `acquire_engine_lock(engine_id: str)` (async context manager: lazily loads engine, evicts oldest **idle** heavy engine when `loaded_heavy >= max_loaded_heavy_models`, raises `EngineBusyError` if all loaded heavy engines are currently in-use!)
    - `acquire_ws_slot()` (async context manager enforcing `max_concurrent_ws`, raises `EngineBusyError`)
  - `JobStore(ttl_sec: int = 900)`: `create_job(...) -> str`, `set_processing(job_id)`, `set_completed(job_id, result)`, `set_failed(job_id, error_code, message)`, `get_job(job_id) -> JobStatusResponse | None`, `cleanup_expired()`.

- [ ] **Step 1: Write the failing tests in `worker/tests/test_registry_and_jobs.py`**

Include tests for:
1. `test_missing_optional_dependency_marks_engine_unavailable_without_crashing`
2. `test_heavy_model_eviction_unloads_previous_idle_engine_when_cap_is_one`
3. `test_heavy_model_eviction_does_not_unload_engine_actively_in_use` (holds lock on engine A, acquires engine B -> raises `EngineBusyError`, verifies `engine_a.unload_calls == 0` — covers Review Focus #3!)
4. `test_ws_slot_limit_raises_busy_and_releases_on_exit`
5. `test_job_store_lifecycle_and_ttl_expiry` (fake clock advancing past `ttl_sec` returns `None`).
6. `test_validate_language_resolves_alias_and_rejects_unsupported` (`"zh-HK"` -> `"yue"` on engine supporting `"yue"`, raises `UnsupportedLanguageError` on `["zh"]`-only engine).

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_registry_and_jobs.py -v"`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `base.py`, `registry.py`, and `jobs.py`**

Track active usage count (`in_flight[engine_id]`) and LRU order (`OrderedDict`) under a coordinator `asyncio.Lock`. When evicting to fit a new heavy model, iterate LRU candidates with `in_flight == 0`; if none are idle, raise `EngineBusyError("All heavy model slots are currently busy")`. On `unload()`, call `gc.collect()` and conditionally call `torch.cuda.empty_cache()` if `torch` is imported and CUDA available.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_registry_and_jobs.py -v"`
Expected: PASS.

- [ ] **Step 5: Commit**

Run: `cmd /c "git add worker/app/adapters worker/app/registry.py worker/app/jobs.py worker/tests/test_registry_and_jobs.py && git commit -m \"feat(worker): add adapter contract, VRAM-safe registry, and async job store\""`

---

### Task 4: FastAPI Server, Unified REST/WS Contract, Auth, CORS/CORP & Static Mount

**Files:**
- Create: `worker/app/main.py`
- Test: `worker/tests/test_api_contract.py`

**Interfaces:**
- Consumes: `load_settings`, `EngineRegistry`, `JobStore`, `decode_audio_bytes`, `normalize_script`, `pcm_s16le_bytes_to_float32`, `StreamEvent`.
- Produces:
  - `create_app(settings=None, languages=None, configs=None, adapter_factories=None) -> FastAPI`
  - Endpoints:
    - `GET /api/health` -> `{"status": "ok", "mode": "worker", "offline": bool, "device": str, "opencc_available": bool}`
    - `GET /api/capabilities` -> `{"default_engine": str | None, "languages": list[LanguageEntry], "engines": list[EngineCapability], "opencc_available": bool, "max_upload_mb": int}`
    - `POST /api/transcribe` (multipart: `file`, `engine`, `language`, `itn`, `script`) -> `202` `{"success": true, "job_id": str, "status": "queued"}`
    - `GET /api/transcribe/{job_id}` -> `200` `JobStatusResponse` (or `404` `JOB_NOT_FOUND`)
    - `WS /ws/realtime` (optional `?token=...`) -> `start` -> `ready` -> binary PCM -> `partial`/`final` -> `stop` -> `done`
    - Static mount at `/` when `settings.serve_frontend_dist` points to a built `dist/` dir (with `COOP: same-origin` + `COEP: credentialless` headers on HTML/JS/WASM responses and SPA fallback to `index.html`).

- [ ] **Step 1: Write the failing tests in `worker/tests/test_api_contract.py`**

Include tests using FastAPI `TestClient` + a `FakeEngine` adapter:
1. `test_health_and_capabilities_endpoints`
2. `test_async_file_transcribe_submit_and_poll_to_completion`
3. `test_file_too_large_returns_413_with_cors_and_corp_headers` (`max_upload_mb=1`, upload 2 MB -> `413`, `error_code == "FILE_TOO_LARGE"`, assert `access-control-allow-origin` and `cross-origin-resource-policy: cross-origin` present — covers Review Focus #1!)
4. `test_bearer_token_required_when_api_token_set_and_present_on_401_corp` (HTTP missing/wrong token -> `401` with CORP/CORS headers; WS missing token -> close `1008`; valid `?token=` succeeds)
5. `test_ws_realtime_happy_path_start_stream_stop_done`
6. `test_ws_binary_before_start_and_odd_pcm_emit_error_and_release_slot` (covers Review Focus #2: verify second WS connection immediately succeeds after the bad one closes!)
7. `test_static_dist_serving_sets_coop_coep_headers_and_spa_fallback` (`tmp_path` fake `index.html`).

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_api_contract.py -v"`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `worker/app/main.py`**

Ensure a middleware adds `Cross-Origin-Resource-Policy: cross-origin` and CORS headers on **all** `/api/*` responses AND custom exception handlers (including `HTTPException`, `RequestValidationError`, and uncaught exceptions). Check `max_upload_mb` via streaming read / `Content-Length` before buffering huge uploads into RAM. Run file jobs in `asyncio.create_task` using `registry.acquire_engine_lock(engine_id)` and `asyncio.to_thread` for blocking inference. Add `uvicorn` module entrypoint (`app = create_app()`).

- [ ] **Step 4: Run test to verify it passes**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_api_contract.py -v"`
Expected: PASS.

- [ ] **Step 5: Commit**

Run: `cmd /c "git add worker/app/main.py worker/tests/test_api_contract.py && git commit -m \"feat(worker): implement FastAPI async job, WS streaming, auth, CORS/CORP, and static serving\""`

---

### Task 5: FunASR Adapters (SenseVoiceSmall, Paraformer Native Streaming, Paraformer WS Proxy)

**Files:**
- Create: `worker/app/adapters/funasr_sensevoice.py`
- Create: `worker/app/adapters/funasr_paraformer_native.py`
- Create: `worker/app/adapters/funasr_paraformer_ws.py`
- Test: `worker/tests/test_funasr_adapters.py`

**Interfaces:**
- Consumes: `BaseASREngine`, `StreamSession`, `StreamEvent`, `EngineConfig`, `TranscriptionResult`, `TranscriptionSegment`, `pcm_s16le_bytes_to_float32`.
- Produces:
  - `strip_sensevoice_tags(raw_text: str) -> tuple[str, str | None]` (strips `<|...|>` tags, extracts detected language code e.g. `yue`, `zh`, `en`)
  - `FunAsrSenseVoiceAdapter(config, model_loader=None)` (`realtime_mode="vad-chunked"`, default languages `["auto", "zh", "yue", "en"]`)
  - `FunAsrParaformerNativeAdapter(config, model_loader=None)` (`realtime_mode="native-streaming"`, chunk cache config `chunk_size=[0, 10, 5]`, `encoder_chunk_look_back=4`, `decoder_chunk_look_back=1`, default languages `["zh"]`)
  - `FunAsrParaformerWsAdapter(config, ws_connector=None)` (`realtime_mode="2pass"`, proxies FunASR JSON + binary PCM protocol to `config.ws_url`, default `ws://localhost:10095`, `heavy=False`)

- [ ] **Step 1: Write the failing tests in `worker/tests/test_funasr_adapters.py`**

```python
def test_strip_sensevoice_tags_extracts_yue_and_cleans_text():
    clean, lang = strip_sensevoice_tags("<|yue|><|NEUTRAL|><|Speech|><|withitn|>你好，今日天氣好好。")
    assert clean == "你好，今日天氣好好。"
    assert lang == "yue"

def test_sensevoice_file_and_vad_chunked_streaming_with_fake_model(): ...
def test_paraformer_native_streaming_passes_cache_and_is_final(): ...
def test_paraformer_ws_proxy_translates_2pass_events_and_offline_file(): ...
def test_paraformer_ws_unreachable_reports_clean_error(): ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_funasr_adapters.py -v"`
Expected: FAIL.

- [ ] **Step 3: Implement all three FunASR adapters**

- `funasr_sensevoice.py`: lazy imports `funasr.AutoModel`; uses energy/RMS VAD helper (pluggable with `fsmn-vad`) to emit rolling `partial` events every `~0.6 s` of active speech and `final` on silence/end-of-utterance.
- `funasr_paraformer_native.py`: lazy imports `funasr.AutoModel`; maintains per-session `cache = {}` and feeds `chunk_stride` sample windows incrementally for true low-latency streaming; flushes with `is_final=True` on `finish()`. Optionally loads companion offline/punc/VAD models when configured in `config.options`.
- `funasr_paraformer_ws.py`: uses `websockets.asyncio.client` (no extra Java/Spring needed); translates `2pass-online` / `online` → `partial`, `2pass-offline` / `offline` → `final`; validates URL scheme (`ws://` or `wss://`). Marks `available=False` gracefully when `websockets` unavailable or config missing `ws_url`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_funasr_adapters.py -v"`
Expected: PASS.

- [ ] **Step 5: Commit**

Run: `cmd /c "git add worker/app/adapters/funasr_*.py worker/tests/test_funasr_adapters.py && git commit -m \"feat(worker): add FunASR SenseVoiceSmall, Paraformer native, and WS proxy adapters\""`

---

### Task 6: Faster-Whisper, TinyASR Python & OpenAI-Compatible Adapters + Default Registry Wiring

**Files:**
- Create: `worker/app/adapters/faster_whisper_adapter.py`
- Create: `worker/app/adapters/tinyasr_adapter.py`
- Create: `worker/app/adapters/openai_compat_adapter.py`
- Modify: `worker/app/registry.py` (export `default_adapter_factories()` registering all 6 worker engine types)
- Test: `worker/tests/test_other_adapters.py`

**Interfaces:**
- Consumes: `BaseASREngine`, `EngineConfig`, `StreamEvent`, `TranscriptionResult`, `TranscriptionSegment`.
- Produces:
  - `whisper_supports_cantonese(model_size: str) -> bool` (`"large-v3" in model_size.lower()`)
  - `FasterWhisperAdapter(config, model_loader=None)` (`realtime_mode="vad-chunked"`, enforces `condition_on_previous_text=False` on stream chunks, strips `yue` from capability if `not whisper_supports_cantonese(model_size)`)
  - `TinyAsrPythonAdapter(config, model_loader=None)` (`realtime_mode="native-streaming"`, `heavy=False`, returns `available=False` on Windows without wheel with explanatory `reason`)
  - `OpenAiCompatAdapter(config, http_client=None)` (`realtime_mode="vad-chunked"`, `heavy=False`, posts WAV bytes to `<base_url>/v1/audio/transcriptions`)
  - `default_adapter_factories() -> dict[str, Callable[[EngineConfig], BaseASREngine]]`

- [ ] **Step 1: Write the failing tests in `worker/tests/test_other_adapters.py`**

```python
def test_faster_whisper_capability_enforces_yue_only_on_large_v3():
    small_adapter = FasterWhisperAdapter(make_cfg(model_size="small", languages=["auto", "zh", "yue", "en"]))
    turbo_adapter = FasterWhisperAdapter(make_cfg(model_size="large-v3-turbo", languages=["auto", "zh", "yue", "en"]))
    assert "yue" not in small_adapter.describe().languages
    assert "yue" in turbo_adapter.describe().languages

def test_faster_whisper_stream_sets_condition_on_previous_text_false(): ...
def test_tinyasr_python_reports_unavailable_on_win32_without_wheel(monkeypatch): ...
def test_openai_compat_adapter_posts_multipart_wav_and_parses_text(): ...
def test_default_adapter_factories_cover_all_six_engine_types(): ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_other_adapters.py -v"`
Expected: FAIL.

- [ ] **Step 3: Implement the three adapters and wire `default_adapter_factories()` in `worker/app/registry.py` and `worker/app/main.py`**

- `faster_whisper_adapter.py`: maps `"auto"` to `language=None`; enables `vad_filter=True`; forces `condition_on_previous_text=False` on streaming chunks.
- `tinyasr_adapter.py`: lazy-imports `tinyasr`; loads `<model_dir>/<pack>.tzf.gz` (`zh.tzf.gz`, `yue.tzf.gz`, `en-es-it-pt.tzf.gz`); if `sys.platform == "win32"` and import fails, `available=False` with `"tinyasr PyPI wheels are only published for Linux x86-64 / macOS arm64; use TinyASR WASM in browser or run worker on Linux/Docker"`.
- `openai_compat_adapter.py`: encodes 16 kHz float32 audio into in-memory WAV and POSTs multipart form using `httpx.AsyncClient` with optional Bearer key from `os.getenv(config.api_key_env)`.

- [ ] **Step 4: Run full worker test suite**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests -v"`
Expected: PASS (all tests across Tasks 1–6 pass).

- [ ] **Step 5: Commit**

Run: `cmd /c "git add worker/app/adapters worker/app/registry.py worker/app/main.py worker/tests/test_other_adapters.py && git commit -m \"feat(worker): add Faster-Whisper, TinyASR Python, and OpenAI-compatible adapters\""`

---

### Task 7: Frontend Scaffold, Shared Language Registry, Engine Clients & Dynamic Control Strip

**Files:**
- Create: `frontend/package.json`
- Create: `frontend/vite.config.js` (alias `@config` → `../config`, Vitest jsdom config)
- Create: `frontend/index.html`
- Create: `frontend/src/main.jsx`
- Create: `frontend/src/config/languages.js`
- Create: `frontend/src/engines/tinyasrWasm.js`
- Create: `frontend/src/engines/remoteWorker.js`
- Create: `frontend/public/tinyasr/worker.js`
- Create: `frontend/public/tinyasr/README.md` (documents Apache-2.0 source assets + `VITE_TINYASR_ASSET_BASE`)
- Create: `frontend/src/components/HeaderBar.jsx`
- Create: `frontend/src/components/LanguageSelect.jsx`
- Create: `frontend/src/components/ServerSettingsDrawer.jsx`
- Test: `frontend/src/__tests__/languages.test.js`
- Test: `frontend/src/__tests__/remoteWorker.test.js`
- Test: `frontend/src/__tests__/tinyasrWasm.test.js`
- Test: `frontend/src/__tests__/LanguageSelect.test.jsx`

**Interfaces:**
- Consumes: `../config/languages.json`, worker REST/WS contract from Task 4.
- Produces:
  - `getEnabledLanguages(registry) -> Array<{code, label, nativeLabel, aliases}>`
  - `filterLanguagesForEngine(registry, engineCapability) -> Array<...>`
  - `resolveFallbackLanguage(currentCode, allowedLanguages) -> {code: string, changed: boolean}`
  - `TINYASR_PACKS`: `{ zh: { file: 'zh.tzf.gz', mb: 36 }, yue: { file: 'yue.tzf.gz', mb: 37.9 }, en: { file: 'en-es-it-pt.tzf.gz', mb: 38 } }`, `TINYLID_PACK: { file: 'tinylid.bin.gz', mb: 4 }`, `MAX_BROWSER_FILE_BYTES = 25 * 1024 * 1024`
  - `createTinyAsrWasmClient({ assetBase, workerFactory, fetchImpl })` implementing `{ describe(), checkPackCached(lang), ensurePack(lang, onProgress), transcribeFile(file, opts), startStream(opts) }` — **explicitly handles Review Focus #4**: if `tinylid` returns a language not in `TINYASR_PACKS` or disabled in `languages.json`, returns `{ status: 'needs_language_choice', detectedLanguage }` with human-readable message; if pack is supported but uncached, returns `{ status: 'needs_download', detectedLanguage, pack }`.
  - `createRemoteWorkerClient({ baseUrl, getToken, fetchImpl, wsFactory })` implementing `{ health(), capabilities(), submitTranscribeJob(file, opts), pollJob(jobId, onProgress), transcribeFile(file, opts, onProgress), openRealtimeStream(opts) }` (passes `?token=` on WS URL, Bearer header on HTTP).
  - Components: `<HeaderBar />`, `<LanguageSelect />`, `<ServerSettingsDrawer />` (saves custom URL in `localStorage`, bearer token in `sessionStorage` only; supports `?worker=<url>` confirmation banner rather than auto-connecting).

- [ ] **Step 1: Scaffold `frontend/` with React 19, Vite 6, Vitest, `@testing-library/react`, `jsdom`**

Run: `cmd /c "mkdir frontend && ..."` or write `frontend/package.json`, `frontend/vite.config.js`, `frontend/index.html`, then `cmd /c "npm --prefix frontend install"`.

- [ ] **Step 2: Write the failing Vitest tests**

Tests must assert:
- `filterLanguagesForEngine` excludes disabled languages (`ja`/`ko`) and returns only intersection with `engine.languages`.
- `resolveFallbackLanguage("yue", [{code:"zh"}])` returns `{ code: "zh", changed: true }`; prefers `"auto"` when available.
- `remoteWorker.pollJob` polls until `completed` and surfaces `FILE_TOO_LARGE` / `BUSY` errors cleanly; WS URL converts `https://` → `wss://` and appends `?token=`.
- `tinyasrWasm` enforces `25 MB` browser file cap, detects `crossOriginIsolated` for multi-thread vs single-thread flag, and handles `tinylid` detecting an uncached (`needs_download`) or unsupported (`needs_language_choice`) language without hanging (Review Focus #4!).
- `<LanguageSelect />` renders native labels (`廣東話 / 粵語`) and displays notice when fallback changed language.

- [ ] **Step 3: Run Vitest to verify tests fail**

Run: `cmd /c "npm --prefix frontend test -- --run"`
Expected: FAIL.

- [ ] **Step 4: Implement `languages.js`, `remoteWorker.js`, `tinyasrWasm.js`, `public/tinyasr/worker.js`, `HeaderBar.jsx`, `LanguageSelect.jsx`, and `ServerSettingsDrawer.jsx`**

Note for `public/tinyasr/worker.js`: load `tinyasr.js` / `tinyasr.wasm` from configurable `assetBase` (`import.meta.env.VITE_TINYASR_ASSET_BASE || '/tinyasr/'`) with clean error reporting when the compiled WASM binary isn't staged yet (and provide `scripts/download_models.py` / `public/tinyasr/README.md` instructions to fetch the Apache-2.0 prebuilt web assets from `dkaraush/tinyasr` or build via `cargo` — never stub fake transcripts).

- [ ] **Step 5: Run Vitest to verify tests pass**

Run: `cmd /c "npm --prefix frontend test -- --run"`
Expected: PASS.

- [ ] **Step 6: Commit**

Run: `cmd /c "git add frontend && git commit -m \"feat(frontend): scaffold SPA, shared language registry, engine clients, and control strip\""`

---

### Task 8: Frontend Transcription Tabs, AudioWorklet Capture, Styling & Browser Smoke Test

**Files:**
- Create: `frontend/public/pcm-worklet.js`
- Create: `frontend/src/components/WaveformVisualizer.jsx`
- Create: `frontend/src/components/FileTranscription.jsx`
- Create: `frontend/src/components/RealtimeTranscription.jsx`
- Create: `frontend/src/utils/exportTranscript.js` (`formatSrt`, `downloadTextFile`)
- Create: `frontend/src/App.jsx`
- Create: `frontend/src/App.css`
- Create: `frontend/src/index.css`
- Test: `frontend/src/__tests__/exportAndTabs.test.jsx`
- Test: `frontend/scripts/smoke.mjs` (optional Playwright verification if available)

**Interfaces:**
- Consumes: `HeaderBar`, `LanguageSelect`, `ServerSettingsDrawer`, `createTinyAsrWasmClient`, `createRemoteWorkerClient` from Task 7.
- Produces: complete working SPA build in `frontend/dist/` with:
  - Engine selector grouped by `In-Browser`, `FunASR`, `Whisper`, `TinyASR`, `Custom` + latency badge (`Streaming` / `2-Pass` / `VAD-Chunked`).
  - Shared `LanguageSelect`, `ITN` toggle (default ON), `Script` selector (`As-is`, `Traditional`, `Simplified` disabled unless worker reports `opencc_available: true`).
  - File tab: drag/drop (`wav`, `mp3`, `mp4`, `flac`, `ogg`, `webm`, `m4a`, `aac`, `wma`, `pcm`), TinyASR pack download progress bar, async job elapsed indicator, detected language badge, processing vs audio duration, Copy, `.txt` & `.srt` download, Clear.
  - Real-time tab: `AudioWorklet` (`/pcm-worklet.js`) 16 kHz mono Int16 PCM capture (~128–200 ms chunks) with `ScriptProcessorNode` fallback, live waveform, finalized vs dimmed partial text, per-utterance language badge, Copy, `.txt` download, Clear, graceful disconnect banner offering one-click fallback to In-Browser TinyASR.
  - Header brand `OmniASR Demo` with mode pill (`In-Browser (Offline Ready)` / `Worker Connected · <device>` / `Worker Offline (using Browser Demo)`).

- [ ] **Step 1: Write the failing tests in `frontend/src/__tests__/exportAndTabs.test.jsx`**

Assert:
- `formatSrt([{start: 0, end: 2.5, text: "你好"}])` outputs exact SRT timestamp format `00:00:00,000 --> 00:00:02,500`.
- Switching from an engine supporting `["auto","zh","yue","en"]` to one supporting `["zh"]` updates `LanguageSelect` and resets selection with inline notice.
- `FileTranscription` displays async job status progression (`queued` → `processing` → result text + detected language badge).
- `Script` selector disables `Traditional`/`Simplified` when `opencc_available` is `false`.

- [ ] **Step 2: Run Vitest to verify it fails**

Run: `cmd /c "npm --prefix frontend test -- --run"`
Expected: FAIL.

- [ ] **Step 3: Implement `pcm-worklet.js`, `exportTranscript.js`, `WaveformVisualizer.jsx`, `FileTranscription.jsx`, `RealtimeTranscription.jsx`, `App.jsx`, `App.css`, `index.css`**

Keep the dark glassmorphism visual polish consistent with the original `FunASR` app while adding crisp responsive layout, clear latency badges, and accessible labels/focus states. Avoid storing bearer tokens anywhere except `sessionStorage`.

- [ ] **Step 4: Run Vitest and production Vite build**

Run: `cmd /c "npm --prefix frontend test -- --run && npm --prefix frontend run build"`
Expected: all Vitest tests PASS, `frontend/dist/` builds with zero errors.

- [ ] **Step 5: Browser smoke test against built `frontend/dist` + live FastAPI worker (no mocks needed for static shell)**

Start worker serving `SERVE_FRONTEND_DIST=frontend/dist` briefly (with explicit timeout & clean teardown in Python/Node `try/finally`) and verify HTTP 200 on `/`, `/api/health`, `/api/capabilities`, plus `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` headers. Verify in UI/Playwright if installed (never `networkidle` on dev server, always explicit `15000 ms` timeout & clean `finally` close).

- [ ] **Step 6: Commit**

Run: `cmd /c "git add frontend && git commit -m \"feat(frontend): implement File/Realtime tabs, AudioWorklet capture, SRT export, and dark UI\""`

---

### Task 9: Free Online Demo Deployment (Firebase Hosting + Colab GPU Notebook)

**Files:**
- Create: `firebase.json`
- Create: `.firebaserc.example`
- Create: `notebooks/colab_asr_worker.ipynb`
- Test: `worker/tests/test_deploy_configs.py`

**Interfaces:**
- Produces:
  - `firebase.json` serving `frontend/dist` with SPA rewrite `** -> /index.html` and headers:
    - `Cross-Origin-Opener-Policy: same-origin`
    - `Cross-Origin-Embedder-Policy: credentialless`
    - `Cache-Control` long-lived immutable for `/assets/*` and `/tinyasr/*.wasm`
  - `notebooks/colab_asr_worker.ipynb` (valid nbformat v4 JSON) with cells:
    1. Check GPU (`nvidia-smi` / `torch.cuda.is_available()`) & choose optional engines (`INSTALL_FUNASR`, `INSTALL_WHISPER`, `INSTALL_TINYASR`, `INSTALL_OPENCC`, `WHISPER_MODEL_SIZE = "large-v3-turbo"`).
    2. Clone or upload `OmniASR` worker + `config/` and install `requirements-core.txt` + selected optional requirement files.
    3. Generate random `WORKER_API_TOKEN` (optional toggle) and write runtime `engines.yaml` enabling selected engines on CUDA.
    4. Launch `uvicorn app.main:app --host 127.0.0.1 --port 8000` in background + verify `/api/health`.
    5. Download `cloudflared` Linux binary, start `cloudflared tunnel --url http://127.0.0.1:8000`, parse and print the `https://*.trycloudflare.com` URL + token for pasting into **Server Settings**.

- [ ] **Step 1: Write the failing test in `worker/tests/test_deploy_configs.py`**

Validate:
- `firebase.json` parses, `hosting.public == "frontend/dist"`, has SPA rewrite, and contains both `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless`.
- `notebooks/colab_asr_worker.ipynb` is valid nbformat v4 JSON with non-empty code cells, references `requirements-core.txt`, `cloudflared`, `trycloudflare.com`, and `WORKER_API_TOKEN`, and contains zero Google Cloud Speech API imports/calls.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_deploy_configs.py -v"`
Expected: FAIL (`FileNotFoundError`).

- [ ] **Step 3: Create `firebase.json`, `.firebaserc.example`, and `notebooks/colab_asr_worker.ipynb`**

- [ ] **Step 4: Run test to verify it passes**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_deploy_configs.py -v"`
Expected: PASS.

- [ ] **Step 5: Commit**

Run: `cmd /c "git add firebase.json .firebaserc.example notebooks worker/tests/test_deploy_configs.py && git commit -m \"feat(deploy): add Firebase Hosting config and 1-click Colab GPU notebook\""`

---

### Task 10: Air-Gapped Linux Offline Production Packaging, LAN TLS & Docs

**Files:**
- Create: `worker/Dockerfile`
- Create: `deploy/offline/docker-compose.yml`
- Create: `deploy/offline/Caddyfile`
- Create: `scripts/download_models.py`
- Create: `scripts/start_offline.sh`
- Create: `scripts/start_offline.ps1`
- Create: `README.md`
- Modify: `worker/tests/test_deploy_configs.py` (add dry-run tests for `download_models.py`, Dockerfile/Compose/Caddyfile checks)

**Interfaces:**
- Produces:
  - `scripts/download_models.py --engines <csv> --languages <csv> --output ./models [--include-tinyasr-wasm] [--dry-run]` — prints or downloads exact FunASR (`SenseVoiceSmall`, `paraformer-zh-streaming`, `fsmn-vad`), Faster-Whisper (`large-v3-turbo` / configured), and TinyASR (`zh.tzf.gz`, `yue.tzf.gz`, `en-es-it-pt.tzf.gz`, `tinylid.bin.gz`) artifacts into `./models/`.
  - `worker/Dockerfile` — multi-stage Linux build: stage 1 builds `frontend/dist` with Node 22; stage 2 (`python:3.11-slim` + `ffmpeg`) installs `requirements-core.txt` + build-arg optional extras (`INSTALL_FUNASR`, `INSTALL_WHISPER`, `INSTALL_TINYASR`, `INSTALL_OPENCC`), copies `worker/`, `config/`, and built `frontend/dist`, sets `SERVE_FRONTEND_DIST=/app/frontend/dist`.
  - `deploy/offline/docker-compose.yml` — runs `omniasr-worker` with `./models:/models:ro`, `OFFLINE_MODE=true`, `HF_HUB_OFFLINE=1`, `MODELSCOPE_OFFLINE=1`, plus optional `lan-tls` profile running `caddy:2` with `Caddyfile` (`tls internal` + COOP/COEP headers) for HTTPS LAN IP access (`getUserMedia` + `SharedArrayBuffer`).
  - `scripts/start_offline.sh` (Linux) & `scripts/start_offline.ps1` (Windows dev runner; gracefully skips `tinyasr` wheel).
  - `README.md` — concise setup guide covering: Quick Start (Browser demo), Firebase Hosting deploy, Colab GPU demo, Adding a New Language, Adding a New Engine Adapter, and Air-Gapped Linux + LAN TLS production rollout.

- [ ] **Step 1: Add failing tests to `worker/tests/test_deploy_configs.py`**

Test:
- `python scripts/download_models.py --engines funasr-sensevoice,tinyasr --languages zh,yue,en --dry-run --output tmp_path` exits `0` and lists `zh.tzf.gz`, `yue.tzf.gz`, `en-es-it-pt.tzf.gz`, `tinylid.bin.gz`, and `iic/SenseVoiceSmall` + `fsmn-vad`.
- `deploy/offline/docker-compose.yml` parses cleanly and sets `OFFLINE_MODE=true`, `HF_HUB_OFFLINE=1`, `MODELSCOPE_OFFLINE=1`.
- `deploy/offline/Caddyfile` includes `tls internal`, `Cross-Origin-Opener-Policy`, `Cross-Origin-Embedder-Policy`, and `reverse_proxy`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests\test_deploy_configs.py -v"`
Expected: FAIL.

- [ ] **Step 3: Implement `worker/Dockerfile`, `deploy/offline/docker-compose.yml`, `deploy/offline/Caddyfile`, `scripts/download_models.py`, `scripts/start_offline.sh`, `scripts/start_offline.ps1`, and `README.md`**

- [ ] **Step 4: Run complete verification suite (worker pytest + frontend Vitest + frontend build)**

Run: `cmd /c "worker\.venv\Scripts\pytest worker\tests -v && npm --prefix frontend test -- --run && npm --prefix frontend run build"`
Expected: 100% PASS, clean build output.

- [ ] **Step 5: Commit**

Run: `cmd /c "git add worker/Dockerfile deploy scripts README.md worker/tests/test_deploy_configs.py && git commit -m \"feat(offline): add Linux Docker, LAN Caddy TLS, model downloader, and docs\""`
