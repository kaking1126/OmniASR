# TinyASR WASM Assets

OmniASR uses **TinyASR** (`dkaraush/tinyasr`, Apache-2.0 License) for optional always-on, zero-cost in-browser speech recognition.

> **Important:** The compiled `.wasm` binary and quantized `.tzf.gz` / `.bin.gz` model packs are **not committed** to this repository (packs total ~116 MB). The browser worker never produces fake transcripts when these assets are missing; it reports a clear `WASM_ASSETS_MISSING` error instead.

## Model Packs & Approximate Sizes

| Language Code | Filename | Approx. Size | Notes |
| --- | --- | --- | --- |
| `zh` | `zh.tzf.gz` | ~36 MB | Putonghua (Mandarin) INT4 Zipformer |
| `yue` | `yue.tzf.gz` | ~37.9 MB | Cantonese INT4 Zipformer |
| `en` | `en-es-it-pt.tzf.gz` | ~38 MB | Multi-language pack containing English |
| `auto` (LID) | `tinylid.bin.gz` | ~4 MB | Whisper-tiny 4-bit language ID encoder |

## Configuration

Set `VITE_TINYASR_ASSET_BASE` at build time (see `frontend/.env.example`):

- **Default (Offline / Self-Hosted):** `/tinyasr/`
  Stage the files below into `frontend/public/tinyasr/` (or serve them at `/tinyasr/` in your offline bundle).
- **Online Demo CDN:**
  ```env
  VITE_TINYASR_ASSET_BASE=https://huggingface.co/TelegramMessenger/TinyASR/resolve/main
  ```
  Ensure the CDN host sends permissive CORS headers (`Access-Control-Allow-Origin: *`) and `Cross-Origin-Resource-Policy: cross-origin` so pages running under `COOP: same-origin` / `COEP: credentialless` can load assets.

## Sourcing Apache-2.0 Web Assets

1. Upstream project: `https://github.com/dkaraush/tinyasr` (Apache-2.0)
2. Download or build the WebAssembly loader (`tinyasr.js` + `tinyasr.wasm`) from the upstream `web/` package (or build with `cargo` / `wasm-pack`).
3. Download the needed `.tzf.gz` and `tinylid.bin.gz` packs using `scripts/download_models.py --engines tinyasr --languages zh,yue,en --include-tinyasr-wasm --output ./models` (or manually from the upstream Hugging Face / GitHub releases).
4. Copy `tinyasr.js`, `tinyasr.wasm`, and the `.tzf.gz` / `tinylid.bin.gz` files into `frontend/public/tinyasr/` before building for offline deployment.

## Multi-Threading Note

When the page is cross-origin isolated (`COOP: same-origin` + `COEP: credentialless`, configured in `firebase.json`, Vite preview, and the offline Caddyfile), the worker enables multi-threaded `SharedArrayBuffer` execution. If isolation is unavailable, it automatically degrades to single-threaded WASM SIMD128.
