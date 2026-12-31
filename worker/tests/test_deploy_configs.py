"""Tests for online demo deployment configs and offline packaging."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

try:
    import yaml
except ImportError:  # pragma: no cover - fallback only if PyYAML missing
    yaml = None

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_firebase_hosting_config_sets_isolation_headers_and_spa_rewrite() -> None:
    firebase_path = REPO_ROOT / "firebase.json"
    assert firebase_path.is_file(), "firebase.json is missing"
    data = json.loads(firebase_path.read_text(encoding="utf-8"))

    hosting = data["hosting"]
    assert hosting["public"] == "frontend/dist"

    rewrites = hosting.get("rewrites", [])
    assert any(
        r.get("source") == "**" and r.get("destination") == "/index.html"
        for r in rewrites
    ), "SPA fallback rewrite ** -> /index.html is missing"

    headers_by_source: dict[str, dict[str, str]] = {}
    for entry in hosting.get("headers", []):
        source = entry["source"]
        target = headers_by_source.setdefault(source, {})
        for item in entry.get("headers", []):
            target[item["key"].lower()] = item["value"]

    all_headers = {}
    for hdrs in headers_by_source.values():
        all_headers.update(hdrs)

    assert all_headers.get("cross-origin-opener-policy") == "same-origin"
    assert all_headers.get("cross-origin-embedder-policy") == "credentialless"

    asset_cache = headers_by_source.get("/assets/**", {}) or headers_by_source.get("/assets/*", {})
    assert "immutable" in asset_cache.get("cache-control", "")

    wasm_cache = (
        headers_by_source.get("/tinyasr/*.wasm", {})
        or headers_by_source.get("/tinyasr/**/*.wasm", {})
    )
    assert "immutable" in wasm_cache.get("cache-control", "")


def test_firebaserc_example_is_valid_json() -> None:
    path = REPO_ROOT / ".firebaserc.example"
    assert path.is_file(), ".firebaserc.example is missing"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "projects" in data and "default" in data["projects"]


def test_colab_notebook_is_valid_nbformat_v4_with_no_gcp_speech_calls() -> None:
    nb_path = REPO_ROOT / "notebooks" / "colab_asr_worker.ipynb"
    assert nb_path.is_file(), "notebooks/colab_asr_worker.ipynb is missing"
    raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw)

    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 4

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    assert all("".join(c.get("source", [])).strip() for c in code_cells)

    joined_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
    for required in (
        "INSTALL_FUNASR",
        "INSTALL_WHISPER",
        "INSTALL_TINYASR",
        "INSTALL_OPENCC",
        'WHISPER_MODEL_SIZE = "large-v3-turbo"',
        "USE_GOOGLE_DRIVE_CACHE",
        "omniasr-demo-kaking.web.app",
        "MAX_LOADED_HEAVY_MODELS = 2",
        "effective_max_heavy",
        "ctranslate2",
        "requirements-core.txt",
        "WORKER_API_TOKEN",
        "engines.yaml",
        "uvicorn app.main:app --host 127.0.0.1 --port 8000",
        "--ws-ping-interval 20",
        "cloudflared",
        "trycloudflare.com",
        "?worker=",
    ):
        assert required in joined_code, f"Colab notebook missing required marker: {required}"

    # Token must never be embedded in the printable ?worker= URL
    for line in joined_code.splitlines():
        if "?worker=" in line:
            assert "WORKER_API_TOKEN" not in line and "token=" not in line

    forbidden_markers = (
        "google.cloud.speech",
        "google-cloud-speech",
        "speech.SpeechClient",
        "speech_v1",
        "speech_v2",
        "googleapis.com/v1/speech",
    )
    lower_raw = raw.lower()
    for marker in forbidden_markers:
        assert marker.lower() not in lower_raw, f"Forbidden GCP Speech reference found: {marker}"


def test_download_models_dry_run_lists_required_artifacts(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts" / "download_models.py"
    assert script.is_file(), "scripts/download_models.py is missing"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--engines",
            "funasr-sensevoice,funasr-paraformer-native,faster-whisper,tinyasr",
            "--languages",
            "zh,yue,en",
            "--output",
            str(tmp_path),
            "--include-tinyasr-wasm",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"dry-run failed: {proc.stderr}\n{proc.stdout}"
    output = proc.stdout + proc.stderr

    for artifact in (
        "iic/SenseVoiceSmall",
        "fsmn-vad",
        "paraformer-zh-streaming",
        "large-v3-turbo",
        "zh.tzf.gz",
        "yue.tzf.gz",
        "en-ru-uk.tzf.gz",
        "tinylid.bin.gz",
        "silero_vad.onnx.gz",
        "wasm",
    ):
        assert artifact.lower() in output.lower(), f"Expected artifact missing from dry-run: {artifact}"


def test_docker_compose_offline_and_lan_tls_profile() -> None:
    compose_path = REPO_ROOT / "deploy" / "offline" / "docker-compose.yml"
    assert compose_path.is_file(), "deploy/offline/docker-compose.yml is missing"
    text = compose_path.read_text(encoding="utf-8")

    assert "./models:/models:ro" in text
    assert "OFFLINE_MODE" in text and "true" in text.lower()
    assert "HF_HUB_OFFLINE" in text and "1" in text
    assert "MODELSCOPE_OFFLINE" in text and "1" in text
    assert "lan-tls" in text
    assert "caddy:2" in text
    assert "Caddyfile" in text

    if yaml is not None:
        parsed = yaml.safe_load(text)
        services = parsed["services"]
        assert "omniasr-worker" in services
        worker_env = services["omniasr-worker"]["environment"]
        assert str(worker_env["OFFLINE_MODE"]).lower() == "true"
        assert str(worker_env["HF_HUB_OFFLINE"]) == "1"
        assert str(worker_env["MODELSCOPE_OFFLINE"]) == "1"
        assert "./models:/models:ro" in services["omniasr-worker"]["volumes"]
        assert "caddy" in services
        assert "lan-tls" in services["caddy"].get("profiles", [])
        assert services["caddy"]["image"] == "caddy:2"


def test_caddyfile_sets_internal_tls_isolation_headers_and_reverse_proxy() -> None:
    caddyfile_path = REPO_ROOT / "deploy" / "offline" / "Caddyfile"
    assert caddyfile_path.is_file(), "deploy/offline/Caddyfile is missing"
    text = caddyfile_path.read_text(encoding="utf-8")

    for required in (
        "tls internal",
        "Cross-Origin-Opener-Policy",
        "same-origin",
        "Cross-Origin-Embedder-Policy",
        "credentialless",
        "reverse_proxy",
    ):
        assert required in text, f"Caddyfile missing required directive: {required}"


def test_dockerfile_multistage_and_offline_scripts_exist() -> None:
    dockerfile = REPO_ROOT / "worker" / "Dockerfile"
    assert dockerfile.is_file(), "worker/Dockerfile is missing"
    df_text = dockerfile.read_text(encoding="utf-8")
    for required in (
        "node:22",
        "python:3.11-slim",
        "ffmpeg",
        "requirements-core.txt",
        "INSTALL_FUNASR",
        "INSTALL_WHISPER",
        "INSTALL_TINYASR",
        "INSTALL_OPENCC",
        "SERVE_FRONTEND_DIST=/app/frontend/dist",
    ):
        assert required in df_text, f"Dockerfile missing: {required}"

    sh_path = REPO_ROOT / "scripts" / "start_offline.sh"
    ps1_path = REPO_ROOT / "scripts" / "start_offline.ps1"
    readme_path = REPO_ROOT / "README.md"
    assert sh_path.is_file()
    assert ps1_path.is_file()
    assert readme_path.is_file()

    ps1_text = ps1_path.read_text(encoding="utf-8").lower()
    assert "tinyasr" in ps1_text and "skip" in ps1_text

    readme_text = readme_path.read_text(encoding="utf-8")
    for section in (
        "Quick Start",
        "Firebase Hosting",
        "Colab",
        "Local PC Backup Tunnel",
        "Adding a New Language",
        "Adding a New Engine Adapter",
        "Air-Gapped Linux",
        "LAN TLS",
    ):
        assert section in readme_text, f"README.md missing section: {section}"


def test_demo_tunnel_backup_scripts_security_and_line_endings() -> None:
    ps1_path = REPO_ROOT / "scripts" / "start_demo_tunnel.ps1"
    sh_path = REPO_ROOT / "scripts" / "start_demo_tunnel.sh"
    assert ps1_path.is_file(), "scripts/start_demo_tunnel.ps1 is missing"
    assert sh_path.is_file(), "scripts/start_demo_tunnel.sh is missing"

    ps1_text = ps1_path.read_text(encoding="utf-8")
    for required in (
        "omniasr-demo-kaking.web.app",
        "CLOUDFLARE_TUNNEL_TOKEN",
        "WORKER_API_TOKEN",
        "--ws-ping-interval",
        "trycloudflare.com",
        "?worker=",
        "tinyasr",
        "Skipping",
    ):
        assert required in ps1_text, f"start_demo_tunnel.ps1 missing: {required}"

    sh_bytes = sh_path.read_bytes()
    assert b"\r\n" not in sh_bytes, "scripts/start_demo_tunnel.sh must use LF line endings"
    sh_text = sh_bytes.decode("utf-8")
    for required in (
        "omniasr-demo-kaking.web.app",
        "CLOUDFLARE_TUNNEL_TOKEN",
        "WORKER_API_TOKEN",
        "--ws-ping-interval 20",
        "trycloudflare.com",
        "?worker=",
    ):
        assert required in sh_text, f"start_demo_tunnel.sh missing: {required}"
