# OmniASR

Multilingual, pluggable speech-to-text (ASR) web application featuring an always-on \$0 browser demo (Firebase Hosting + **TinyASR WASM**) and a unified Python FastAPI worker supporting **FunASR** (`SenseVoiceSmall`, `Paraformer` native streaming & Docker WS proxy), **Faster-Whisper**, **TinyASR** (Python native on Linux/macOS), and **OpenAI-compatible** HTTP endpoints.

Zero paid cloud speech APIs are used anywhere in this repository.

## Architecture

- **Frontend (`frontend/`):** React 19 + Vite 6 SPA served statically on Firebase Hosting (or directly by the FastAPI worker in offline mode). Uses `AudioWorklet` 16 kHz Int16 PCM capture with `ScriptProcessorNode` fallback.
- **Shared Language Registry (`config/languages.json`):** Single source of truth consumed by both the UI and worker (`auto`, `zh` Putonghua, `yue` Cantonese, `en` English enabled by default; `ja` and `ko` pre-listed as disabled).
- **Worker (`worker/`):** Unified FastAPI contract:
  - `GET /api/health`
  - `GET /api/capabilities`
  - `POST /api/transcribe` (async job submit -> `202 Accepted`, `<= 95 MB` default cap)
  - `GET /api/transcribe/{job_id}` (polling, avoids Cloudflare 100 s timeout)
  - `WS /ws/realtime` (low-latency `native-streaming`, `2pass`, or `vad-chunked` PCM streaming)
- All HTTP responses (including `401`/`413`/`422`/`500` errors) emit CORS headers and `Cross-Origin-Resource-Policy: cross-origin` so pages isolated with `COOP: same-origin` / `COEP: credentialless` can talk to remote Colab tunnels.

## Quick Start

### Browser Demo (Local Dev)

```bash
npm --prefix frontend install
npm --prefix frontend run dev
```

For production build + tests:

```bash
npm --prefix frontend test -- --run
npm --prefix frontend run build
```

TinyASR WASM model packs are configured via `VITE_TINYASR_ASSET_BASE` (default `/tinyasr/` for offline bundles), while `tinyasr.js` + `tinyasr.wasm` stay locally hosted via `VITE_TINYASR_WASM_BASE` (default `/tinyasr/`). For online demos, point `VITE_TINYASR_ASSET_BASE` to `https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models`. See [frontend/public/tinyasr/README.md](frontend/public/tinyasr/README.md) for the exact packs (`zh.tzf.gz`, `yue.tzf.gz`, `en-ru-uk.tzf.gz`, `tinylid.bin.gz`, `silero_vad.onnx.gz`).

### Local Worker (Windows / Linux)

```powershell
# Windows (automatically skips tinyasr wheel)
.\scripts\start_offline.ps1 -InstallExtras opencc
```

```bash
# Linux
./scripts/start_offline.sh --install-extras opencc
```

Run worker unit and contract tests:

```bash
worker/.venv/Scripts/pytest worker/tests -v   # Windows
worker/.venv/bin/pytest worker/tests -v       # Linux / macOS
```

## Firebase Hosting Deploy

`firebase.json` serves `frontend/dist` with:
- SPA fallback rewrite (`** -> /index.html`)
- `Cross-Origin-Opener-Policy: same-origin`
- `Cross-Origin-Embedder-Policy: credentialless`
- Immutable caching on `/assets/**` and `/tinyasr/*.wasm`

Deploy steps (no billing card required):

1. Copy `.firebaserc.example` to `.firebaserc` and replace `your-firebase-project-id`.
2. Build the frontend for online CDN packs (keeps `tinyasr.wasm` local at `/tinyasr/`):
   ```powershell
   $env:VITE_TINYASR_ASSET_BASE="https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
   npm --prefix frontend run build
   ```
3. Deploy: `firebase deploy --only hosting`.

## Colab GPU Demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kaking1126/OmniASR/blob/main/notebooks/colab_asr_worker.ipynb)

Use [notebooks/colab_asr_worker.ipynb](notebooks/colab_asr_worker.ipynb) to run heavy GPU engines (`FunASR SenseVoiceSmall`, `Paraformer` native streaming, `Faster-Whisper large-v3-turbo`) on Colab credits (card-free):

1. Click **Open In Colab** above (or open `notebooks/colab_asr_worker.ipynb` in Google Colab) and select a GPU runtime (`T4` or better).
2. `REPO_URL` defaults to `https://github.com/kaking1126/OmniASR.git` (`main`). Toggle `INSTALL_FUNASR`, `INSTALL_WHISPER`, `INSTALL_TINYASR`, `INSTALL_OPENCC`.
3. Keep `WHISPER_MODEL_SIZE = "large-v3-turbo"` (or `large-v3`) for native Cantonese (`yue`). `MAX_LOADED_HEAVY_MODELS` defaults to `2` on GPU (auto-clamped to `1` on CPU) for fast switching.
4. Optionally enable `USE_GOOGLE_DRIVE_CACHE = True` to persist downloaded weights (~3.5 GB) under Google Drive for ~20 s repeat startups.
5. `CORS_ORIGINS` defaults to `https://omniasr-demo-kaking.web.app,http://localhost:5173`. Run Cells 1–5; Cell 5 starts a `cloudflared` Quick Tunnel and prints a `1-Click UI Link` (`?worker=<tunnel_url>`, without the token) plus the `WORKER_API_TOKEN` to paste separately into **Server Settings** (`sessionStorage` only).
6. Run Cell 6 when finished and disconnect the runtime so Colab credits are not consumed idly.

## Local PC Backup Tunnel

Run the same FastAPI worker on your own PC (Windows or Linux/macOS) with zero Colab quota limits and expose it via Cloudflare Tunnel:

```powershell
# Windows (Quick Tunnel; skips tinyasr wheel automatically)
.\scripts\start_demo_tunnel.ps1 -InstallExtras funasr,whisper,opencc

# Optional fixed Cloudflare Named Tunnel
$env:CLOUDFLARE_TUNNEL_TOKEN = "<token>"
.\scripts\start_demo_tunnel.ps1 -PublicUrl "https://asr-demo.yourdomain.com"
```

```bash
# Linux / macOS (Quick Tunnel)
./scripts/start_demo_tunnel.sh --install-extras funasr,whisper,opencc

# Optional fixed Cloudflare Named Tunnel
CLOUDFLARE_TUNNEL_TOKEN="<token>" ./scripts/start_demo_tunnel.sh --public-url "https://asr-demo.yourdomain.com"
```

Both scripts require `cloudflared` (`winget install --id Cloudflare.cloudflared` on Windows), lock `CORS_ORIGINS` to `https://omniasr-demo-kaking.web.app,http://localhost:5173`, generate a random `WORKER_API_TOKEN` per run, enable 20 s WebSocket keepalives, and stop both processes cleanly on `Ctrl+C`.

## Adding a New Language

1. Add or enable the BCP-47 entry in [config/languages.json](config/languages.json):
   ```json
   {
     "code": "fr",
     "label": "French",
     "nativeLabel": "Français",
     "enabled": true,
     "aliases": ["fr-FR"]
   }
   ```
2. Add the canonical language code to each supporting engine's `languages` list in `config/engines.yaml` (copied from [config/engines.example.yaml](config/engines.example.yaml)) and adapter capability metadata.
3. For TinyASR, download the matching `.tzf.gz` pack and register it in `frontend/src/engines/tinyasrWasm.js` and `scripts/download_models.py`.
4. No React component code changes are required — `LanguageSelect` updates dynamically from `config/languages.json` intersected with active engine capabilities.

## Adding a New Engine Adapter

1. Create a subclass of `BaseASREngine` in `worker/app/adapters/` implementing:
   - `describe() -> EngineCapability`
   - `load()` / `unload()`
   - `transcribe_file(audio_f32, language, itn) -> TranscriptionResult`
   - `create_stream_session(language, itn) -> StreamSession`
2. Register its factory key in `default_adapter_factories()` in `worker/app/registry.py`.
3. Add a corresponding entry in `config/engines.example.yaml` (set `heavy: true` for GPU/VRAM-intensive models so LRU eviction protects VRAM).
4. Add mocked contract tests under `worker/tests/`.

If an engine needs zero Python code and exposes `/v1/audio/transcriptions`, enable the existing `openai-compat` entry in `engines.yaml` instead.

## Air-Gapped Linux + LAN TLS Production Rollout

### 1. Stage Models (Online Machine, Once)

Preview exact artifacts without ML packages installed:

```bash
python scripts/download_models.py \
  --engines funasr-sensevoice,funasr-paraformer-native,faster-whisper,tinyasr \
  --languages zh,yue,en \
  --output ./deploy/offline/models \
  --include-tinyasr-wasm \
  --dry-run
```

Run without `--dry-run` (after installing the optional requirements matching the engines you selected) to download `iic/SenseVoiceSmall`, `fsmn-vad`, `paraformer-zh-streaming`, Faster-Whisper `large-v3-turbo`, TinyASR packs (`zh.tzf.gz`, `yue.tzf.gz`, `en-ru-uk.tzf.gz`, `tinylid.bin.gz`, `silero_vad.onnx.gz`), and `tinyasr.wasm`. Copy the downloaded packs into `frontend/public/tinyasr/` if serving TinyASR WASM offline.

### 2. Build & Transfer Docker Image

```bash
docker build -f worker/Dockerfile \
  --build-arg INSTALL_FUNASR=true \
  --build-arg INSTALL_WHISPER=true \
  --build-arg INSTALL_TINYASR=true \
  --build-arg INSTALL_OPENCC=true \
  -t omniasr-worker:offline .

docker save omniasr-worker:offline | gzip > omniasr-worker-offline.tar.gz
```

Transfer `omniasr-worker-offline.tar.gz`, `deploy/offline/`, and `./models/` to the air-gapped Linux host and run `docker load -i omniasr-worker-offline.tar.gz`.

### 3. Run Offline (`localhost` Only)

```bash
cd deploy/offline
docker compose up -d
```

The container mounts `./models:/models:ro`, sets `OFFLINE_MODE=true`, `HF_HUB_OFFLINE=1`, `MODELSCOPE_OFFLINE=1`, and serves the built UI at `http://localhost:8000` with zero outbound network calls.

### 4. Run Offline on LAN with Local TLS (LAN TLS)

Modern browsers block `getUserMedia()` (microphone) and `SharedArrayBuffer` (multi-threaded WASM) on plain `http://<lan-ip>`. Enable the bundled `caddy:2` profile using `tls internal` + COOP/COEP headers:

```bash
cd deploy/offline
LAN_HOST=192.168.1.50 docker compose --profile lan-tls up -d
```

Export Caddy's local root CA and trust it on client devices/browsers:

```bash
docker cp omniasr-caddy:/data/caddy/pki/authorities/local/root.crt ./omniasr-local-ca.crt
```

Open `https://192.168.1.50` from LAN clients to use microphone streaming and multi-threaded TinyASR WASM offline.
