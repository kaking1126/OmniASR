# Multilingual Pluggable ASR Web App — Design Document

**Date:** 2026-12-31  
**Status:** Approved  
**Target Workspace:** `C:\Users\kakin\source\repos\OmniASR`

---

## 1. Intent & Why

The existing `FunASR` web app (`funasr-frontend` + `funasr-backend`) only supports local Mandarin-focused transcription wired to `localhost:8080` and a local FunASR Docker container on `localhost:10095`.

The user is building a **demo-first, zero-cost online speech-to-text web app** that:
1. Demonstrates both **audio file-to-text** and **real-time microphone speech-to-text**.
2. Supports **Putonghua (Mandarin), English, and Cantonese** at launch, with a structure that makes adding more languages straightforward.
3. Runs online for free (for occasional demo traffic, no regular usage) using the Google ecosystem (Firebase Hosting for the frontend and optionally monthly Google Colab credits for GPU model hosting) **without calling Google Cloud Speech-to-Text APIs**.
4. Connects cleanly to **separate / local ASR model engines**—specifically **TinyASR**, **FunASR** (matching the user's future production stack), **Whisper** (`faster-whisper`), and future engines—so that switching later to **100% offline local production (zero internet)** requires configuration/weight staging only, not a rewrite.

The user explicitly confirmed it is fine to drop and re-develop the application.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Zero-cost, always-on online demo:** Static React frontend hosted on Firebase Hosting (`*.web.app`, no billing card required), with an in-browser **TinyASR WebAssembly** engine so visitors can test basic transcription even when no Colab GPU session is active.
- **Pluggable multi-model worker:** A single Python FastAPI ASR worker exposing one unified HTTP + WebSocket contract with pluggable adapters for:
  - **FunASR — SenseVoiceSmall** (multilingual, auto-detect, rich punctuation/ITN)
  - **FunASR — Paraformer (Native Streaming)** (`paraformer-zh-streaming` in-process Python adapter so Paraformer can be demoed in Colab without Docker, with optional offline rescoring/punctuation/VAD)
  - **FunASR — Paraformer (Docker WS Proxy)** (proxy to an existing FunASR Docker WebSocket server at `ws://` or `wss://`, default `ws://localhost:10095`)
  - **Faster-Whisper** (`large-v3-turbo` / `large-v3` required for native Cantonese `yue`; smaller models supported for EN/ZH/etc.)
  - **TinyASR (Python native)** (lightweight Linux/macOS CPU/edge engine using `tinyasr` PyPI package)
  - **Custom / OpenAI-compatible HTTP endpoint** (slot for future external/local engines such as `speaches`, `whisper.cpp` server, or custom ASR microservices)
- **True low-latency real-time transcription:** Real-time speech prioritizes genuinely low-latency streaming—native chunked streaming (`paraformer-zh-streaming`, `paraformer-ws` 2-pass, `tinyasr` streaming Zipformer) and fast VAD-gated rolling updates (~0.5–0.8 s cadence on GPU) for non-streaming models (`SenseVoiceSmall`, `Faster-Whisper`).
- **Timeout-proof file transcription:** Short demo clips (default ≤ 95 MB to stay safely under Cloudflare Quick Tunnel's 100 MB limit). File transcription uses async job submission + polling so slower CPU/offline conversions can take as long as needed without hitting Cloudflare's 100-second HTTP timeout.
- **Language extensibility:** Canonical BCP-47 language registry (`auto`, `zh`, `yue`, `en` enabled initially; extensible by config/JSON with zero UI code changes). UI language dropdown filters dynamically against the active engine's reported capabilities.
- **Seamless Demo ↔ Offline Production parity:** Same built frontend and same FastAPI worker run 100% locally on **Linux (Docker/native)** with pre-downloaded model weights, zero outbound network calls, and **optional local TLS for LAN IP browser access**.
- **Google Colab GPU demo notebook:** One-click notebook to run the FastAPI worker on a Colab GPU (using monthly Colab credits), expose it over a temporary HTTPS tunnel (`cloudflared` quick tunnel), and connect it from the UI's Server Settings drawer.

### Non-Goals
- User accounts, authentication databases, multi-tenant billing, or persistent server-side transcript history.
- High-concurrency/24×7 production traffic scaling on free tiers.
- Using Google Cloud Speech-to-Text (`Chirp`) or any paid cloud ASR API.
- Training or fine-tuning ASR models.
- Maintaining Java Spring Boot (`funasr-backend`) feature parity.

### Anti-Goals (failures even if technically working)
- **Calling Google Cloud Speech APIs** or leaking any cloud-only dependency into the offline production path.
- **Requiring a credit card / paid tier** just to keep the basic demo URL alive.
- **Hard-coding `zh` / `yue` / `en` lists across React components** so adding a 4th language requires editing multiple UI files.
- **Claiming Cantonese (`yue`) works on Whisper models older than `large-v3` / `large-v3-turbo`** or silently falling back to Mandarin without warning the user.
- **Hanging or broken browser demo when Colab is offline** (must degrade gracefully to in-browser TinyASR with clear status).

---

## 3. Constraints & Technical Grounding

1. **Google Ecosystem Hosting:**
   - **Firebase Hosting** (`*.web.app`) serves static assets free with HTTPS, no credit card, and zero cold starts.
   - **Google Colab** provides GPU credits for interactive demo sessions, not permanent 24×7 hosting or fixed URLs.
   - For multi-threaded WASM (`SharedArrayBuffer`), browsers require Cross-Origin Isolation headers (`COOP: same-origin`, `COEP: credentialless` or `require-corp`). Remote worker responses (including Colab tunnels) must send matching CORS and `Cross-Origin-Resource-Policy: cross-origin` headers so cross-origin isolation does not block API calls or WebSockets.
2. **TinyASR (`dkaraush/tinyasr`, Apache-2.0):**
   - Browser WASM mode runs INT4 Zipformer models (~30–38 MiB/pack, ~40–46 MB RAM) inside Web Workers with WASM SIMD128 and single-threaded fallback.
   - Language packs:
     - Putonghua (`zh`): `zh.tzf.gz`
     - Cantonese (`yue`): `yue.tzf.gz` (~37.9 MiB)
     - English (`en`): `en-es-it-pt.tzf.gz` (multi-language pack containing `en`)
   - **Single-language-per-session limit:** TinyASR requires one explicit language per session; auto-detection uses bundled `tinylid.bin.gz` (~4 MiB Whisper-tiny 4-bit encoder) to pick a language before loading/selecting a pack.
   - **Offline asset requirement:** Browser WASM binary + `.tzf.gz` packs must be fetchable from local/configured base URL (`VITE_TINYASR_ASSET_BASE`), defaulting to a configurable self-hosted or CDN URL in demo mode and local `dist/models/` in offline mode.
3. **FunASR:**
   - `iic/SenseVoiceSmall` supports `auto`, `zh`, `yue`, `en`, `ja`, `ko` with ITN. Output may include `<|...|>` metadata tokens (language/emotion/event); strip tags by default for clean text (optional toggle to show detected language/tags).
   - `paraformer-zh-streaming` / existing FunASR Docker WebSocket (`ws://localhost:10095`, 2-pass) is primarily Mandarin (with limited English); declare exact supported languages in capability metadata rather than advertising Cantonese on it.
4. **Faster-Whisper:**
   - Native `yue` token exists only in **`large-v3`** and **`large-v3-turbo`**. Smaller models (`tiny`, `base`, `small`, `medium`, `large-v2`) must NOT advertise `yue` in their capability list.
   - Streaming uses a VAD-gated rolling/utterance buffer with `condition_on_previous_text=False` to prevent repetition loops.
5. **Offline Platform, LAN Access & Tunnel Limits:**
   - Primary offline production target is **Linux (Docker or native)**. Because the `tinyasr` PyPI package only ships prebuilt wheels for **Linux x86-64** and **macOS arm64** (no `win_amd64` wheel), `tinyasr` is placed in an optional platform-gated `requirements-tinyasr.txt` so Windows dev setups never fail.
   - For **LAN IP access** in future production, browsers block `getUserMedia()` (microphone) and `SharedArrayBuffer` (multi-threaded WASM) on plain `http://<lan-ip>`, so the offline Docker setup includes a local TLS reverse-proxy profile (e.g., Caddy / Nginx with `tls internal` or `mkcert`).
   - Cloudflare Quick Tunnels (`*.trycloudflare.com`) enforce a hard **100 MB** upload cap (HTTP 413) and **100-second** response timeout (HTTP 524). File upload enforces a ≤ 95 MB client/server cap and uses async job submission + polling.
6. **Development Environment:**
   - Windows host, currently no Git repository initialized at workspace root.

---

## 4. Approaches Considered

| Approach | Summary | Tradeoffs | Decision |
| --- | --- | --- | --- |
| **1. Static Frontend (Firebase Hosting) + In-Browser TinyASR + Pluggable Python FastAPI Worker** | Rewrite as a static React + Vite frontend (Firebase Hosting, \$0, no billing card) with built-in TinyASR WASM fallback and a decoupled Python FastAPI multi-model worker (FunASR, Faster-Whisper, TinyASR, custom HTTP). Same worker serves `frontend/dist` directly in offline production. | Smallest codebase, always-on \$0 demo without credit card or cold start, native Python ecosystem for all ASR engines, clean demo↔offline parity. First-time browser visitors download ~35 MB TinyASR pack per language; no central server DB/auth. | **Selected** |
| **2. React + Python FastAPI Gateway on Cloud Run + Separate Worker** | Host frontend + gateway on Google Cloud Run (scales to zero), connect to separate Colab/local model worker. | Better if server-side auth, API-key hiding, or transcript storage is needed later. Requires billing card on Google Cloud, has cold starts, and has no built-in model when Colab is off unless another container runs. | Rejected (unnecessary infra & card requirement for demo) |
| **3. Keep Java Spring Boot Gateway + Separate Python Worker** | Retain `funasr-backend` as proxy in front of a new Python multi-model worker. | Only worthwhile if future production standardizes on Java Spring Boot. Two backend languages, heavier memory (~1.5–2 GB), slower startup. | Rejected (user approved clean rewrite) |

**Why Approach 1:** It satisfies all three targets—zero-cost online demo with zero credit card, pluggable local engines matching production (`FunASR`, `TinyASR`, `Whisper`, custom), and extensible multilingual support—with minimal moving parts.

---

## 5. Architecture & Design

```mermaid
flowchart LR
    subgraph Browser["Browser (React + Vite SPA)"]
        UI["UI: File Tab / Realtime Tab\nEngine + Language + Server Switch"]
        Reg["Language Registry Client\n(capabilities-driven)"]
        TIn["In-Browser Adapter:\nTinyASR WASM Worker\n(always-on \$0 demo)"]
        RemoteClient["Remote Engine Client\n(REST + WebSocket)"]
        UI --> Reg
        UI --> TIn
        UI --> RemoteClient
    end

    subgraph Hosting["Online Demo Hosting (Optional Split)"]
        FB["Firebase Hosting (*.web.app)\nStatic SPA + COOP/COEP headers"]
        Colab["Google Colab GPU Notebook\n(Cloudflared HTTPS/WSS tunnel)"]
    end

    subgraph Worker["Python FastAPI ASR Worker (Same for Colab & Offline Local)"]
        API["Unified API:\nGET /api/health\nGET /api/capabilities\nPOST /api/transcribe\nWS /ws/realtime"]
        Static["Optional Static Mount:\nfrontend/dist + /models\n(Offline Single-Process Mode)"]
        Adapters["Pluggable Engine Adapters"]
        API --> Adapters
        Adapters --> E1["FunASR SenseVoiceSmall"]
        Adapters --> E2["FunASR Paraformer Native Streaming"]
        Adapters --> E3["FunASR Paraformer WS Proxy (:10095)"]
        Adapters --> E4["Faster-Whisper (large-v3-turbo / etc.)"]
        Adapters --> E5["TinyASR Python (Linux/macOS)"]
        Adapters --> E6["Custom / OpenAI-Compatible HTTP"]
    end

    FB -.serves.-> Browser
    RemoteClient -->|"HTTPS / WSS\n(Demo: Colab URL\nProd: http://localhost:8000)"| API
    Colab -.runs.-> Worker
```

### 5.1 Repository Layout (Target)

```text
FunASR/
├── config/
│   ├── languages.json            # Canonical BCP-47 language registry (single source of truth)
│   └── engines.example.yaml      # Worker engine definitions & offline model paths
├── frontend/                     # New React + Vite SPA
│   ├── public/
│   │   └── tinyasr/              # WASM loader/worker assets (models fetched or placed here for offline)
│   ├── src/
│   │   ├── engines/              # Unified browser EngineClient interface:
│   │   │   ├── tinyasrWasm.js    #   In-browser WASM worker adapter
│   │   │   └── remoteWorker.js   #   REST + WS client for FastAPI worker (Colab or localhost)
│   │   ├── config/
│   │   │   └── languages.js      # Loads shared languages.json registry
│   │   ├── components/
│   │   │   ├── HeaderBar.jsx     # Server endpoint selector, Engine switcher, Status badge, Settings trigger
│   │   │   ├── LanguageSelect.jsx# Dynamically filtered by active engine's supported languages
│   │   │   ├── ServerSettingsDrawer.jsx # Add/switch Colab URL, localhost URL, optional bearer token
│   │   │   ├── FileTranscription.jsx
│   │   │   ├── RealtimeTranscription.jsx
│   │   │   └── WaveformVisualizer.jsx
│   │   ├── App.jsx
│   │   └── index.css
│   ├── vite.config.js
│   └── package.json
├── worker/                       # Python FastAPI multi-model ASR worker
│   ├── app/
│   │   ├── main.py               # FastAPI app, CORS/CORP middleware, optional auth, static dist mount
│   │   ├── config.py             # Loads engines.yaml + env vars + languages.json
│   │   ├── schemas.py            # Shared request/response/capability Pydantic models
│   │   ├── audio.py              # FFmpeg / soundfile decoding & resampling to 16 kHz mono float32/int16
│   │   ├── registry.py           # Adapter registration, lazy load, LRU heavy-model eviction, locks
│   │   ├── jobs.py               # In-memory async transcription job queue (submit + poll + TTL cleanup)
│   │   └── adapters/
│   │       ├── base.py           # BaseASREngine ABC (capabilities, transcribe_file, stream_session)
│   │       ├── funasr_sensevoice.py
│   │       ├── funasr_paraformer_native.py  # In-process paraformer-zh-streaming (+ optional offline/punc/VAD)
│   │       ├── funasr_paraformer_ws.py      # Proxy to FunASR Docker ws:// or wss:// (default :10095)
│   │       ├── faster_whisper_adapter.py
│   │       ├── tinyasr_adapter.py
│   │       └── openai_compat_adapter.py     # Generic adapter for future /v1/audio/transcriptions backends
│   ├── tests/                    # Pytest contract & adapter tests (mocked model inference)
│   ├── requirements-core.txt     # Lightweight FastAPI + uvicorn + soundfile/av + python-multipart
│   ├── requirements-tinyasr.txt  # Optional tinyasr (Linux x86_64 / macOS arm64; sys_platform != 'win32')
│   ├── requirements-funasr.txt   # Optional FunASR + modelscope + torch
│   ├── requirements-whisper.txt  # Optional faster-whisper
│   ├── requirements-opencc.txt   # Optional opencc-python-reimplemented (script normalization toggle)
│   └── Dockerfile                # Linux offline container packaging (with FFmpeg)
├── deploy/
│   └── offline/
│       ├── docker-compose.yml    # Worker (serving frontend/dist) + optional Caddy/Nginx TLS proxy for LAN IP
│       └── Caddyfile             # Local HTTPS (tls internal) for LAN getUserMedia + SharedArrayBuffer
├── notebooks/
│   └── colab_asr_worker.ipynb    # 1-click Colab GPU notebook (install deps, start worker, cloudflared URL)
├── firebase.json                 # Firebase Hosting config (SPA rewrite + COOP/COEP headers)
├── scripts/
│   ├── start_offline.sh          # Linux single-command offline runner (models + UI + worker)
│   ├── start_offline.ps1         # Windows dev runner (skips tinyasr wheel automatically)
│   └── download_models.py        # Pre-downloads weights (+ TinyASR WASM/tinylid packs) for air-gapped Linux
└── docs/superpowers/specs/
```

*(Builder call: existing `funasr-frontend/` and `funasr-backend/` will be archived into `legacy/` or left untouched until the new `frontend/` and `worker/` pass verification, then removed upon user confirmation—no destructive deletion without confirmation.)*

---

### 5.2 Extensible Language Registry (`config/languages.json`)

A single JSON schema defines available languages across both frontend and worker:

```json
{
  "version": 1,
  "languages": [
    { "code": "auto", "label": "Auto-detect", "nativeLabel": "自動偵測 / Auto", "enabled": true },
    { "code": "zh", "label": "Putonghua (Mandarin)", "nativeLabel": "普通话", "enabled": true, "aliases": ["cmn", "zh-CN"] },
    { "code": "yue", "label": "Cantonese", "nativeLabel": "廣東話 / 粵語", "enabled": true, "aliases": ["zh-HK", "zh-yue"] },
    { "code": "en", "label": "English", "nativeLabel": "English", "enabled": true, "aliases": ["en-US", "en-GB"] },
    { "code": "ja", "label": "Japanese", "nativeLabel": "日本語", "enabled": false },
    { "code": "ko", "label": "Korean", "nativeLabel": "한국어", "enabled": false }
  ]
}
```

- Adding a new language = add/enable an entry in `config/languages.json` and declare support in the relevant adapter's capability list (plus download the model pack if using TinyASR).
- No React component hardcodes language codes or labels.
- When the user switches engine (e.g., from `SenseVoiceSmall` to `Paraformer WS`), `LanguageSelect` updates automatically to show only languages supported by that engine. If the previously selected language isn't supported, it resets to the engine's default (preferring `auto` if supported, else first supported language) and displays a brief inline notice.

---

### 5.3 Unified Worker API Contract

All HTTP responses include CORS headers (configurable allowed origins, default `*` for demo worker or explicit allow-list in production) and `Cross-Origin-Resource-Policy: cross-origin` so the COOP/COEP-isolated frontend can communicate with remote Colab URLs.

If `WORKER_API_TOKEN` is set, endpoints require `Authorization: Bearer <token>` (or `?token=<token>` query param on WebSocket handshake, since browser `WebSocket` API cannot set custom headers). In offline localhost mode, auth is disabled by default.

#### `GET /api/health`
```json
{ "status": "ok", "mode": "worker", "offline": false, "device": "cuda" }
```

#### `GET /api/capabilities`
Returns all configured engines and their exact capabilities:
```json
{
  "default_engine": "funasr-sensevoice",
  "languages": [ ... ],
  "engines": [
    {
      "id": "funasr-sensevoice",
      "name": "FunASR SenseVoiceSmall",
      "family": "funasr",
      "status": "ready",
      "available": true,
      "supports_file": true,
      "supports_realtime": true,
      "realtime_mode": "vad-chunked",
      "languages": ["auto", "zh", "yue", "en"],
      "loaded": false
    }
  ]
}
```
Engines whose optional Python package or remote upstream is missing still appear with `"available": false` and a `"reason"` string (never crashing worker startup), so users can install only the engines they need.

#### `POST /api/transcribe` (`multipart/form-data` — async job submit)
Enforces `MAX_UPLOAD_MB` (default `95` MB to stay safely under Cloudflare Quick Tunnel's 100 MB cap) and runs transcription in a background worker task so slower CPU/offline conversions never trigger HTTP 524 timeouts.
- **Fields:**
  - `file`: audio file (`wav`, `mp3`, `mp4`, `flac`, `ogg`, `webm`, `m4a`, `aac`, `wma`, `pcm`)
  - `engine`: engine ID (e.g., `funasr-sensevoice`)
  - `language`: canonical language code (e.g., `auto`, `zh`, `yue`, `en`)
  - `itn`: boolean (default `true`, inverse text normalization / punctuation)
  - `script`: `"raw"` (default) | `"traditional"` | `"simplified"` *(optional; applies OpenCC when installed, returns explicit warning/error if requested without OpenCC)*
- **Response (`202 Accepted`):**
```json
{ "success": true, "job_id": "job_01J...", "status": "queued" }
```

#### `GET /api/transcribe/{job_id}` (job status & result polling)
Frontend polls every ~500 ms (backing off to 1.5 s) until `status` is `"completed"` or `"failed"`. Completed jobs expire from memory after configurable TTL (default 15 minutes).
- **While running (`200 OK`):** `{ "success": true, "job_id": "...", "status": "processing", "elapsed_sec": 4.2 }`
- **Completed (`200 OK`):**
```json
{
  "success": true,
  "job_id": "job_01J...",
  "status": "completed",
  "engine": "funasr-sensevoice",
  "language_requested": "yue",
  "language_detected": "yue",
  "text": "你好，今日天氣好好。",
  "segments": [
    { "start": 0.0, "end": 2.4, "text": "你好，今日天氣好好。", "language": "yue" }
  ],
  "duration_sec": 2.4,
  "processing_sec": 0.35
}
```
- **Errors (`4xx`/`5xx` or `status: "failed"`):** `{ "success": false, "error_code": "UNSUPPORTED_LANGUAGE" | "FILE_TOO_LARGE" | "JOB_NOT_FOUND" | "...", "message": "..." }`

#### `WS /ws/realtime`
1. **Client sends init JSON:**
   ```json
   {
     "type": "start",
     "engine": "funasr-paraformer-native",
     "language": "zh",
     "sample_rate": 16000,
     "format": "pcm_s16le",
     "itn": true,
     "script": "raw"
   }
   ```
   *(If `WORKER_API_TOKEN` is enabled, client passes `?token=<token>` on the WS URL.)*
2. **Server confirms:** `{ "type": "ready", "engine": "...", "realtime_mode": "native-streaming" | "2pass" | "vad-chunked" }`
3. **Client streams binary frames:** 16 kHz mono Int16 PCM chunks (~100–200 ms via `AudioWorklet` off the main thread, with `ScriptProcessorNode` fallback) for minimal capture latency.
4. **Server emits JSON events:**
   - Partial: `{ "type": "partial", "text": "...", "language": "yue" }`
   - Final utterance: `{ "type": "final", "text": "...", "language": "yue", "start": 0.0, "end": 2.1 }`
   - Error: `{ "type": "error", "error_code": "...", "message": "..." }`
5. **Client sends stop JSON:** `{ "type": "stop" }`
6. **Server flushes remaining buffer**, emits final utterance if any, emits `{ "type": "done" }`, and closes cleanly.

---

### 5.4 Engine Adapter Behavior & Lifecycle

**VRAM lifecycle & concurrency (`registry.py`):**
- Lazy-load models on first request (configurable `preload` list in `engines.yaml`).
- **Heavy-model eviction:** Keep at most `max_loaded_heavy_models: 1` (configurable) across GPU-heavy engines (`funasr-sensevoice`, `funasr-paraformer-native`, `faster-whisper`) so switching engines on a 15 GB Colab T4 or modest local GPU frees VRAM (`gc.collect()` + `torch.cuda.empty_cache()` when torch is present) instead of OOMing.
- **Inference serialization & session cap:** Protect each model instance with an async lock and enforce configurable `max_concurrent_ws` (default `1` for demo safety) returning a clear `BUSY` error rather than crashing or stalling an active real-time stream.

Each adapter implements `BaseASREngine`:
- `describe() -> EngineCapability`
- `load()` / `unload()`
- `transcribe_file(audio_pcm_f32_16k, language, itn) -> TranscriptionResult`
- `create_stream_session(language, itn) -> StreamSession`

Adapter details:
1. **`tinyasr-wasm` (browser-only, built-in default demo mode):**
   - Runs in a dedicated Web Worker; auto-detects `crossOriginIsolated` for multi-threaded `SharedArrayBuffer` vs single-threaded fallback.
   - Downloads `.tzf.gz` pack on demand into browser IndexedDB/Cache API with visible download progress bar and cached badge.
   - Supports `zh`, `yue`, `en` directly via dedicated packs (`zh.tzf.gz`, `yue.tzf.gz`, `en-es-it-pt.tzf.gz`), plus `auto` using `tinylid.bin.gz`: buffers first ~2 s of speech, detects language once, and locks for that session (prompting to download if that pack isn't cached yet, with manual override).
   - Native Zipformer streaming + 2nd-pass refinement delivers true low-latency live transcription in the browser; File Transcription decodes client-side via `AudioContext.decodeAudioData` (enforcing short demo clip cap e.g. ≤ 25 MB / 10 min in browser mode to avoid RAM exhaustion).
2. **`funasr-sensevoice` (worker):**
   - Uses `funasr.AutoModel(model=<local-path-or-hf-id>, vad_model="fsmn-vad", device=...)`.
   - Supports `auto`, `zh`, `yue`, `en` (and `ja`/`ko` when enabled in `languages.json`).
   - Strips `<|...|>` rich tags from `text` while surfacing detected language code (e.g., `yue`, `zh`, `en`) in `language_detected`.
   - Realtime mode (`vad-chunked`): VAD-gated utterance segmentation with fast rolling partial inference (~0.5–0.8 s cadence on GPU, throttled by inference speed on CPU) for responsive live updates and end-of-utterance inference for `final`.
3. **`funasr-paraformer-native` (worker, in-process Python):**
   - Runs `paraformer-zh-streaming` natively inside Python (demoable directly in **Colab without Docker**), using chunked incremental cache (`chunk_size=[0, 10, 5]`, `encoder_chunk_look_back`, `decoder_chunk_look_back`) for genuinely low-latency `native-streaming` real-time transcription.
   - Optional companion offline/punctuation/VAD models for file transcription (configurable in `engines.yaml`).
   - Default declared languages: `["zh"]` (configurable).
4. **`funasr-paraformer-ws` (worker proxy to existing FunASR Docker server):**
   - Connects to configured `ws://<host>:10095` or `wss://<host>:<port>` (configurable URL in `engines.yaml`) using FunASR's native 2-pass JSON + binary PCM protocol.
   - Translates responses cleanly into the unified async job and `/ws/realtime` (`realtime_mode: "2pass"`) contract.
   - Default declared languages: `["zh"]` (configurable in `engines.yaml` depending on which FunASR Docker checkpoint the user runs, e.g., Mandarin-only vs Cantonese/English image).
5. **`faster-whisper` (worker):**
   - Configurable `model_size` (default `large-v3-turbo` on GPU, `small` or `base` option for CPU).
   - Capability matrix **enforces**: `yue` is advertised *only* when `model_size` contains `large-v3` (e.g., `large-v3` or `large-v3-turbo`).
   - Uses built-in Silero VAD (`vad_filter=True`) and `condition_on_previous_text=False` on streaming chunks (`vad-chunked`, ~0.6–1.0 s interim cadence on GPU).
6. **`tinyasr-python` (worker, Linux/macOS optional):**
   - Uses `tinyasr` PyPI bindings (Linux x86-64 / macOS arm64; gracefully reported `available: false` on Windows dev hosts without a wheel) with local model pack directory configured in `engines.yaml`.
   - Ideal for lightweight CPU-only Linux offline deployments (~45 MB RAM per loaded pack) with native Zipformer streaming.
7. **`openai-compat` (worker):**
   - Sends audio to any configured OpenAI-compatible `/v1/audio/transcriptions` URL (async file job + VAD-chunked realtime), letting users plug in future local servers without writing Python code.

---

### 5.5 Frontend UX & Controls

Preserves and upgrades the clean dark glassmorphism aesthetic of the original app:
- **Header bar:**
  - App brand (`OmniASR` or `FunASR Studio` — builder call: `OmniASR Demo`)
  - Compact status pill showing active mode:
    - `In-Browser (Offline Ready)` when using TinyASR WASM
    - `Worker Connected · <device>` when connected to Colab or Localhost
    - `Worker Offline (using Browser Demo)` on fallback
  - **Server / Model Settings** button opening a drawer/modal to:
    - Choose target: **Built-in Browser (TinyASR)**, **Local Worker (`http://localhost:8000`)**, or **Custom / Colab Worker URL**
    - Optionally enter Bearer Token (kept in `sessionStorage` only—never persisted to disk/URL)
    - Click **Test & Connect** to call `/api/health` + `/api/capabilities` and populate available engines
    - *(Optional convenience)* Support `?worker=<url>` query param **only after** user clicks confirm in a prompt before connecting, avoiding accidental redirects.
- **Control Strip (shared across both tabs):**
  - **Engine Selector** dropdown (grouped by `In-Browser`, `FunASR`, `Whisper`, `TinyASR`, `Custom`; unavailable engines disabled with tooltip showing reason, plus small latency badge: `Streaming` / `2-Pass` / `VAD-Chunked`)
  - **Language Selector** dropdown (dynamically filtered by selected engine's `languages`, showing native label e.g. `廣東話 / 粵語 (Cantonese)`)
  - **ITN / Punctuation toggle** (default ON)
  - **Script output selector** (`As-is` default, optional `Traditional` / `Simplified` enabled when OpenCC is reported available by worker)
- **Tab 1 — File Transcription:**
  - Drag & drop / browse (`wav`, `mp3`, `mp4`, `flac`, `ogg`, `webm`, `m4a`, `aac`, `wma`, `pcm`)
  - Model pack download progress bar (when using TinyASR WASM for a not-yet-cached language)
  - Result card showing: transcript text, detected language badge, processing time vs audio duration, **Copy**, **Download `.txt` / `.srt`** (when segments exist), **Clear**.
- **Tab 2 — Real-time Speech:**
  - Mic start/stop button, live `WaveformVisualizer`
  - Live transcript area distinguishing finalized utterances vs dimmed partial hypothesis
  - Language badge on finalized segments (when engine reports per-utterance detection)
  - Clear, Copy, Download `.txt`
  - Graceful reconnect/fallback banner if remote WebSocket drops mid-session (e.g., Colab disconnects).

---

### 5.6 Online Demo vs. Offline Local Production

#### Online Demo (Zero Cost, No Credit Card)
1. **Frontend:** `firebase deploy --only hosting` publishes `frontend/dist` to `https://<project>.web.app` with:
   - `Cross-Origin-Opener-Policy: same-origin`
   - `Cross-Origin-Embedder-Policy: credentialless` *(falls back safely and permits cross-origin model/tunnel loads; `tinyasr` worker also checks `crossOriginIsolated` and degrades to single-threaded WASM if unavailable)*
   - SPA fallback rewrite to `/index.html`
   - *Note:* No Google Cloud billing account or Cloud Run required.
2. **Always-on Default Engine:** Visitors immediately use **TinyASR WASM** in-browser with zero backend running.
   - *Hosting of `.tzf.gz` packs:* Builder should verify CORS on Hugging Face / GitHub release URLs; packs may also be mirrored under `frontend/public/tinyasr/models/` if size fits Firebase Hosting free limits (10 GB storage, 360 MB/day transfer — note `zh` + `yue` + `en-es-it-pt` total ~110 MB, so direct Hugging Face CDN with CORS is preferred for demo bandwidth, keeping local copy optional for offline mode!).
3. **Optional Colab GPU Demo:** User opens `notebooks/colab_asr_worker.ipynb`, enables free/credit GPU runtime, runs all cells:
   - Installs `worker/requirements-core.txt` + user-selected optional engines (`funasr`, `faster-whisper`)
   - Starts FastAPI worker bound to `127.0.0.1:8000` with optional generated `WORKER_API_TOKEN`
   - Launches `cloudflared tunnel --url http://127.0.0.1:8000` and prints the HTTPS URL + token
   - User pastes URL (+ token) into the live Firebase web app's **Server Settings** drawer to demo FunASR (`SenseVoiceSmall`, `Paraformer`) and `Faster-Whisper` on GPU.

#### Offline Local Production (Linux, LAN-Capable, Zero Internet)
1. **Pre-download stage (once, on a machine with internet):**
   - Run `python scripts/download_models.py --engines funasr-sensevoice,funasr-paraformer-native,tinyasr --languages zh,yue,en` to cache weights locally into `./models/` (including `fsmn-vad`, `tinylid.bin.gz`, and optional browser TinyASR WASM packs).
   - Build the Linux Docker image (`worker/Dockerfile`, bundling Python deps + FFmpeg + built `frontend/dist`) and export/transfer alongside `./models/` onto the air-gapped Linux host.
2. **Air-gapped execution (`localhost` or LAN IP):**
   - Run `deploy/offline/docker-compose.yml` (or `scripts/start_offline.sh`) with `SERVE_FRONTEND_DIST`, `OFFLINE_MODE=true`, `HF_HUB_OFFLINE=1`, `MODELSCOPE_OFFLINE=1`.
   - **For `localhost`-only access:** open `http://localhost:8000`.
   - **For LAN IP access (multiple devices on office/lab network):** enable the bundled **Caddy / Nginx local TLS proxy** (`tls internal` / `mkcert` CA installed on client browsers) so `https://<lan-ip>` satisfies browser secure-context rules required for microphone capture (`getUserMedia`) and multi-threaded TinyASR WASM (`SharedArrayBuffer`).
   - Windows hosts can still use `scripts/start_offline.ps1` for local development (with `tinyasr` wheel automatically skipped via platform marker).
   - Zero outbound internet requests.

---

## 6. Testing & Verification Strategy

- **Worker unit & contract tests (`pytest`):**
  - Mocked adapters verifying `/api/health`, `/api/capabilities` (including `available: false` when optional dependency missing), async job lifecycle (`POST /api/transcribe` → `202` + `GET /api/transcribe/{job_id}` polling, `FILE_TOO_LARGE`, unsupported language, auth token check), and `/ws/realtime` (start → ready with `realtime_mode` → binary PCM → partial/final → stop → done).
  - VRAM lifecycle & concurrency tests: verify switching heavy engines triggers `unload()` on the previous model when `max_loaded_heavy_models=1`, and exceeding `max_concurrent_ws` returns `BUSY`.
  - Capability enforcement tests: `faster-whisper` with `small` must exclude `yue`; `large-v3-turbo` must include `yue`; `languages.json` extension test adding a mock 4th language dynamically.
  - SenseVoice tag-stripping test (`<|yue|><|NEUTRAL|><|Speech|>` → clean text + `language_detected: "yue"`), and optional OpenCC script conversion test.
- **Frontend tests & verification:**
  - Unit checks for dynamic language filtering when switching engines (including fallback when previous language is unsupported).
  - `npm run build` succeeds with zero errors.
  - Playwright/browser smoke test against built `frontend/dist` + worker (mock or tiny local engine) verifying tab switch, Server Settings drawer, capability refresh, language selector filtering, and no console errors.
- **Offline check:** Verify `OFFLINE_MODE=true` sets offline env flags and serves `frontend/dist` with zero external CDN requests (when TinyASR local assets are present).

---

## 7. Open Calls & What's Left to the Builder

### Calls Made by Designer (for user to double-check)
- **App branding:** Named `OmniASR Demo` in UI header (easy to rename).
- **Legacy folders:** Keep `funasr-frontend/` and `funasr-backend/` untouched (or move to `legacy/`) until the new `frontend/` and `worker/` are verified.
- **TinyASR model pack hosting in online demo:** Default to configurable remote CDN URL (Hugging Face / release) with IndexedDB/Cache API caching to stay well inside Firebase Hosting's 360 MB/day free transfer quota; allow local override for offline mode.
- **TinyASR English pack & `auto` behavior:** Uses `en-es-it-pt.tzf.gz` (no standalone mono-English pack). In real-time `auto` mode, buffers ~2 s for `tinylid` and locks onto the detected language for that session (prompting download if uncached), while `SenseVoiceSmall` detects per utterance.
- **Heavy-model VRAM eviction & concurrency:** Default `max_loaded_heavy_models: 1` (evict previous GPU model on engine switch so Colab T4 15 GB doesn't OOM) and `max_concurrent_ws: 1` (configurable in `engines.yaml`), with per-engine async inference locks.
- **Audio capture API & file cap:** Prefer `AudioWorklet` for 16 kHz PCM capture (100–200 ms chunks) with `ScriptProcessorNode` fallback. Default upload cap: `95 MB` on worker (below Cloudflare's 100 MB cap) and `25 MB` / ~10 min in browser TinyASR mode.
- **Default Faster-Whisper model:** `large-v3-turbo` on GPU (so Cantonese works out of the box on Colab), `small` default option on CPU (without advertising `yue` unless upgraded to `large-v3*`).
- **Colab tunnel tool:** `cloudflared` quick tunnel (`trycloudflare.com`, zero account/signup required) rather than `ngrok` (which requires an account/authtoken).
- **Optional OpenCC script normalization:** Kept raw by default; `opencc-python-reimplemented` is an optional extra powering the `Traditional` / `Simplified` toggle if installed.

### Left to the Builder
- Exact pinned dependency versions in `requirements-*.txt` and `package.json` compatible with Python 3.10–3.12 / Colab runtime.
- Exact `dkaraush/tinyasr` prebuilt WASM integration details (fetching/bundling the official Apache-2.0 `web/` WASM + JS glue files, or building via `wasm-pack` / `cargo` if needed—verify CORS and exact asset URLs during implementation).
- Exact VAD thresholds / interim inference intervals for `funasr-sensevoice` and `faster-whisper` streaming.
- Exact CSS polish, responsive breakpoints, and loading animations (matching the existing dark glassmorphism style).
