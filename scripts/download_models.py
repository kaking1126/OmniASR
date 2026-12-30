#!/usr/bin/env python3
"""Pre-download OmniASR model weights and optional TinyASR WASM assets for offline use.

Works in --dry-run mode with zero ML packages installed and zero network access.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

TINYASR_DEFAULT_BASE_URL = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
TINYASR_WASM_DEFAULT_BASE_URL = "https://raw.githubusercontent.com/dkaraush/tinyasr/main/web"
TINYASR_GITHUB_REPO = "https://github.com/dkaraush/tinyasr"

TINYASR_LANGUAGE_PACKS: dict[str, str] = {
    "zh": "zh.tzf.gz",
    "yue": "yue.tzf.gz",
    "en": "en-ru-uk.tzf.gz",
}
TINYLID_PACK = "tinylid.bin.gz"
TINYASR_VAD_PACK = "silero_vad.onnx.gz"
TINYASR_WASM_FILES = ("tinyasr.wasm",)

FUNASR_MODELS: dict[str, tuple[str, str, str]] = {
    "sensevoice": (
        "iic/SenseVoiceSmall",
        "funasr/SenseVoiceSmall",
        "Multilingual SenseVoiceSmall ASR (auto, zh, yue, en)",
    ),
    "vad": (
        "iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        "funasr/fsmn-vad",
        "fsmn-vad voice activity detector for SenseVoiceSmall",
    ),
    "paraformer": (
        "iic/speech_paraformer-zh-streaming_asr_nat-zh-cn-16k-common-vocab8404-online",
        "funasr/paraformer-zh-streaming",
        "paraformer-zh-streaming native streaming model (zh)",
    ),
}

ENGINE_ALIASES: dict[str, str] = {
    "funasr-sensevoice": "funasr-sensevoice",
    "sensevoice": "funasr-sensevoice",
    "funasr-paraformer-native": "funasr-paraformer-native",
    "paraformer": "funasr-paraformer-native",
    "paraformer-native": "funasr-paraformer-native",
    "faster-whisper": "faster-whisper",
    "whisper": "faster-whisper",
    "tinyasr": "tinyasr",
    "tinyasr-python": "tinyasr",
    "tinyasr-wasm": "tinyasr",
}


@dataclass(frozen=True)
class ArtifactPlan:
    kind: str  # "modelscope" | "faster-whisper" | "http" | "wasm" | "note"
    engine: str
    artifact_id: str
    source: str
    dest_rel: str
    description: str


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def build_download_plan(
    engines: list[str],
    languages: list[str],
    whisper_model: str = "large-v3-turbo",
    include_tinyasr_wasm: bool = False,
    tinyasr_base_url: str = TINYASR_DEFAULT_BASE_URL,
    tinyasr_wasm_base_url: str = TINYASR_WASM_DEFAULT_BASE_URL,
) -> list[ArtifactPlan]:
    """Build deterministic list of artifacts required for the selected engines/languages."""
    normalized_engines: list[str] = []
    seen_engines: set[str] = set()
    for raw_eng in engines:
        key = ENGINE_ALIASES.get(raw_eng.lower(), raw_eng.lower())
        if key not in seen_engines:
            seen_engines.add(key)
            normalized_engines.append(key)

    normalized_langs = [lang.lower() for lang in languages if lang.lower() != "auto"]
    plan: list[ArtifactPlan] = []
    base_url = tinyasr_base_url.rstrip("/")
    wasm_base = tinyasr_wasm_base_url.rstrip("/")

    for eng in normalized_engines:
        if eng == "funasr-sensevoice":
            sv_id, sv_dest, sv_desc = FUNASR_MODELS["sensevoice"]
            vad_id, vad_dest, vad_desc = FUNASR_MODELS["vad"]
            plan.append(ArtifactPlan("modelscope", eng, sv_id, sv_id, sv_dest, sv_desc))
            plan.append(ArtifactPlan("modelscope", eng, vad_id, vad_id, vad_dest, vad_desc))
        elif eng == "funasr-paraformer-native":
            pf_id, pf_dest, pf_desc = FUNASR_MODELS["paraformer"]
            plan.append(ArtifactPlan("modelscope", eng, pf_id, pf_id, pf_dest, pf_desc))
        elif eng == "faster-whisper":
            plan.append(
                ArtifactPlan(
                    kind="faster-whisper",
                    engine=eng,
                    artifact_id=f"faster-whisper-{whisper_model}",
                    source=whisper_model,
                    dest_rel=f"faster-whisper/{whisper_model}",
                    description=f"Faster-Whisper CTranslate2 model ({whisper_model})",
                )
            )
            if "yue" in normalized_langs and "large-v3" not in whisper_model.lower():
                plan.append(
                    ArtifactPlan(
                        kind="note",
                        engine=eng,
                        artifact_id="cantonese-warning",
                        source="",
                        dest_rel="",
                        description=(
                            f"WARNING: Whisper model '{whisper_model}' does NOT support native "
                            "Cantonese (yue); use 'large-v3-turbo' or 'large-v3'."
                        ),
                    )
                )
        elif eng == "tinyasr":
            seen_packs: set[str] = set()
            for lang in normalized_langs:
                pack = TINYASR_LANGUAGE_PACKS.get(lang)
                if pack is None:
                    plan.append(
                        ArtifactPlan(
                            kind="note",
                            engine=eng,
                            artifact_id=f"tinyasr-unmapped-{lang}",
                            source="",
                            dest_rel="",
                            description=(
                                f"NOTE: No built-in TinyASR pack mapping for '{lang}'. "
                                f"Check {base_url} for additional Apache-2.0 packs."
                            ),
                        )
                    )
                    continue
                if pack not in seen_packs:
                    seen_packs.add(pack)
                    plan.append(
                        ArtifactPlan(
                            kind="http",
                            engine=eng,
                            artifact_id=pack,
                            source=f"{base_url}/{pack}",
                            dest_rel=f"tinyasr/{pack}",
                            description=f"TinyASR INT4 Zipformer pack for '{lang}'",
                        )
                    )
            plan.append(
                ArtifactPlan(
                    kind="http",
                    engine=eng,
                    artifact_id=TINYLID_PACK,
                    source=f"{base_url}/{TINYLID_PACK}",
                    dest_rel=f"tinyasr/{TINYLID_PACK}",
                    description="TinyASR Whisper-tiny 4-bit language ID encoder (auto mode)",
                )
            )
            plan.append(
                ArtifactPlan(
                    kind="http",
                    engine=eng,
                    artifact_id=TINYASR_VAD_PACK,
                    source=f"{base_url}/{TINYASR_VAD_PACK}",
                    dest_rel=f"tinyasr/{TINYASR_VAD_PACK}",
                    description="Silero VAD ONNX model required by tinyasr_load()",
                )
            )
        else:
            plan.append(
                ArtifactPlan(
                    kind="note",
                    engine=eng,
                    artifact_id=f"external-{eng}",
                    source="",
                    dest_rel="",
                    description=(
                        f"NOTE: Engine '{eng}' has no local weights downloaded by this script "
                        "(external WS/HTTP endpoint or custom engine)."
                    ),
                )
            )

    if include_tinyasr_wasm:
        for filename in TINYASR_WASM_FILES:
            plan.append(
                ArtifactPlan(
                    kind="wasm",
                    engine="tinyasr-wasm",
                    artifact_id=filename,
                    source=f"{wasm_base}/{filename}",
                    dest_rel=f"tinyasr-wasm/{filename}",
                    description=(
                        f"Apache-2.0 TinyASR browser WASM asset ({filename}); "
                        f"copy into frontend/public/tinyasr/ or build from {TINYASR_GITHUB_REPO}"
                    ),
                )
            )

    return plan


def _download_http_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "OmniASR-ModelDownloader/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def execute_download(item: ArtifactPlan, output_dir: Path) -> bool:
    """Download a single artifact. Returns True on success, False if manual step needed."""
    dest = output_dir / item.dest_rel
    if item.kind == "note":
        print(f"  [note] {item.description}")
        return True

    if item.kind == "modelscope":
        try:
            from modelscope import snapshot_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "modelscope is required to download FunASR weights. "
                "Install worker/requirements-funasr.txt first."
            ) from exc
        dest.mkdir(parents=True, exist_ok=True)
        print(f"  [modelscope] {item.source} -> {dest}")
        snapshot_download(model_id=item.source, local_dir=str(dest))
        return True

    if item.kind == "faster-whisper":
        try:
            from faster_whisper.utils import download_model  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is required to download Whisper CTranslate2 weights. "
                "Install worker/requirements-whisper.txt first."
            ) from exc
        dest.mkdir(parents=True, exist_ok=True)
        print(f"  [faster-whisper] {item.source} -> {dest}")
        download_model(item.source, output_dir=str(dest))
        return True

    if item.kind == "http":
        print(f"  [http] {item.source} -> {dest}")
        _download_http_file(item.source, dest)
        return True

    if item.kind == "wasm":
        print(f"  [wasm] {item.source} -> {dest}")
        try:
            _download_http_file(item.source, dest)
            return True
        except urllib.error.URLError as exc:
            print(
                f"  [manual] Could not fetch {item.source} ({exc}). "
                f"Stage Apache-2.0 {item.artifact_id} manually from {TINYASR_GITHUB_REPO} "
                f"(web/ release or build with cargo/wasm-pack) into frontend/public/tinyasr/.",
                file=sys.stderr,
            )
            return False

    return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download OmniASR model weights and optional TinyASR WASM assets for offline deployment."
    )
    parser.add_argument(
        "--engines",
        default="funasr-sensevoice,funasr-paraformer-native,faster-whisper,tinyasr",
        help="Comma-separated engine list (e.g. funasr-sensevoice,funasr-paraformer-native,faster-whisper,tinyasr).",
    )
    parser.add_argument(
        "--languages",
        default="zh,yue,en",
        help="Comma-separated canonical BCP-47 language codes (e.g. zh,yue,en).",
    )
    parser.add_argument(
        "--output",
        default="./models",
        help="Output directory for staged models (default: ./models).",
    )
    parser.add_argument(
        "--whisper-model",
        default="large-v3-turbo",
        help="Faster-Whisper model size (default: large-v3-turbo; required for native Cantonese).",
    )
    parser.add_argument(
        "--tinyasr-base-url",
        default=TINYASR_DEFAULT_BASE_URL,
        help=f"Base URL for TinyASR .tzf.gz / tinylid.bin.gz packs (default: {TINYASR_DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--tinyasr-wasm-base-url",
        default=TINYASR_WASM_DEFAULT_BASE_URL,
        help=f"Base URL for Apache-2.0 TinyASR WASM loader/binary (default: {TINYASR_WASM_DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--include-tinyasr-wasm",
        action="store_true",
        help="Also fetch/document Apache-2.0 TinyASR browser WASM assets (tinyasr.js, tinyasr.wasm).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned artifacts without downloading anything or requiring ML packages.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    engines = _parse_csv(args.engines)
    languages = _parse_csv(args.languages)
    output_dir = Path(args.output)

    plan = build_download_plan(
        engines=engines,
        languages=languages,
        whisper_model=args.whisper_model,
        include_tinyasr_wasm=args.include_tinyasr_wasm,
        tinyasr_base_url=args.tinyasr_base_url,
        tinyasr_wasm_base_url=args.tinyasr_wasm_base_url,
    )

    mode = "DRY RUN" if args.dry_run else "DOWNLOAD"
    print(f"OmniASR Model Staging ({mode})")
    print(f"  Output directory: {output_dir}")
    print(f"  Engines: {', '.join(engines)}")
    print(f"  Languages: {', '.join(languages)}")
    print(f"  Artifacts planned: {len(plan)}")

    for item in plan:
        dest_display = str(output_dir / item.dest_rel) if item.dest_rel else "(info)"
        print(f"  - [{item.kind}] {item.artifact_id} -> {dest_display}")
        if item.source:
            print(f"      source: {item.source}")
        print(f"      {item.description}")

    if args.dry_run:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    had_manual_warning = False
    for item in plan:
        try:
            ok = execute_download(item, output_dir)
            if not ok:
                had_manual_warning = True
        except Exception as exc:
            print(f"ERROR downloading {item.artifact_id}: {exc}", file=sys.stderr)
            return 1

    manifest = {
        "engines": engines,
        "languages": languages,
        "whisper_model": args.whisper_model,
        "include_tinyasr_wasm": args.include_tinyasr_wasm,
        "artifacts": [asdict(item) for item in plan],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote manifest: {manifest_path}")
    if had_manual_warning:
        print(
            "One or more TinyASR WASM files require manual staging; see messages above.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
