# TinyASR WASM Assets

OmniASR uses **TinyASR** (`dkaraush/tinyasr`, Apache-2.0 License) for optional always-on, zero-cost in-browser speech recognition.

> **Staged runtime vs. model packs:** This directory ships `worker.js`, the OmniASR C-API ES module bridge `tinyasr.js`, and the compiled Apache-2.0 `tinyasr.wasm` (~886 KB from `dkaraush/tinyasr/web/tinyasr.wasm`). The quantized `.tzf.gz` / `.bin.gz` / `.onnx.gz` model packs (~116 MB total) are **not committed** to this repository; they are streamed on demand from `VITE_TINYASR_ASSET_BASE` and cached in the browser Cache API.

## Model Packs & Exact Sizes

| Language / Role | Filename | Approx. Size | Notes |
| --- | --- | --- | --- |
| `zh` | `zh.tzf.gz` | ~37.2 MB | Putonghua (Mandarin) INT4 Zipformer (`zh-Hans` / `zh-Hant`) |
| `yue` | `yue.tzf.gz` | ~39.7 MB | Cantonese INT4 Zipformer |
| `en` | `en-ru-uk.tzf.gz` | ~33.4 MB | Multi-language pack containing English (`en`, `ru`, `uk`) |
| `auto` (LID) | `tinylid.bin.gz` | ~3.9 MB | Whisper-tiny 4-bit language ID encoder |
| `vad` (required) | `silero_vad.onnx.gz` | ~1.9 MB | Silero VAD required by `tinyasr_load()` |

## Configuration

- **`VITE_TINYASR_WASM_BASE`** (default `/tinyasr/`): serves `tinyasr.js` and `tinyasr.wasm`.
- **`VITE_TINYASR_ASSET_BASE`** (default `/tinyasr/` for offline bundles):
  - **Online Demo CDN:**
    ```env
    VITE_TINYASR_ASSET_BASE=https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models
    ```
    Verified `200 OK` with `Access-Control-Allow-Origin: *` (`COOP: same-origin` / `COEP: credentialless` compatible).

## Updating Apache-2.0 Web Assets

1. Upstream project: `https://github.com/dkaraush/tinyasr` (Apache-2.0)
2. `tinyasr.wasm` is fetched from `https://raw.githubusercontent.com/dkaraush/tinyasr/main/web/tinyasr.wasm` (single-threaded SIMD128 build; `tinyasr.js` in this directory wraps its exported C API directly).
3. Download offline model packs using `scripts/download_models.py --engines tinyasr --languages zh,yue,en --include-tinyasr-wasm --output ./models` and copy `*.tzf.gz`, `tinylid.bin.gz`, and `silero_vad.onnx.gz` into `frontend/public/tinyasr/` (or your offline volume) before building.

## Threading Note

OmniASR currently stages the universal single-threaded SIMD128 `tinyasr.wasm` build wrapped by `tinyasr.js` (so it runs identically with or without `SharedArrayBuffer`). Cross-origin isolation headers (`COOP: same-origin` + `COEP: credentialless`) remain configured in `firebase.json`, Vite preview, and the offline Caddyfile for future threaded (`tinyasr-mt.wasm`) upgrades.
