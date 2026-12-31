#!/usr/bin/env bash
set -euo pipefail

# OmniASR local PC backup demo runner with Cloudflare Tunnel (Linux / macOS).
# Supports Quick Tunnel (*.trycloudflare.com) by default or an optional Named Tunnel
# via --tunnel-token / CLOUDFLARE_TUNNEL_TOKEN.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
ENGINES_PATH="${ENGINES_PATH:-${REPO_ROOT}/config/engines.example.yaml}"
INSTALL_EXTRAS=""
CORS_ORIGINS="${CORS_ORIGINS:-https://omniasr-demo-kaking.web.app,http://localhost:5173}"
DEMO_UI_URL="${DEMO_UI_URL:-https://omniasr-demo-kaking.web.app}"
MAX_LOADED_HEAVY_MODELS="${MAX_LOADED_HEAVY_MODELS:-0}"
MAX_CONCURRENT_WS="${MAX_CONCURRENT_WS:-1}"
MAX_UPLOAD_MB="${MAX_UPLOAD_MB:-95}"
API_TOKEN="${WORKER_API_TOKEN:-}"
DISABLE_AUTH=false
TUNNEL_TOKEN="${CLOUDFLARE_TUNNEL_TOKEN:-}"
PUBLIC_URL="${PUBLIC_URL:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --engines-path) ENGINES_PATH="$2"; shift 2 ;;
    --install-extras) INSTALL_EXTRAS="$2"; shift 2 ;;
    --cors-origins) CORS_ORIGINS="$2"; shift 2 ;;
    --demo-ui-url) DEMO_UI_URL="$2"; shift 2 ;;
    --max-loaded-heavy-models) MAX_LOADED_HEAVY_MODELS="$2"; shift 2 ;;
    --max-concurrent-ws) MAX_CONCURRENT_WS="$2"; shift 2 ;;
    --max-upload-mb) MAX_UPLOAD_MB="$2"; shift 2 ;;
    --api-token) API_TOKEN="$2"; shift 2 ;;
    --disable-auth) DISABLE_AUTH=true; shift ;;
    --tunnel-token) TUNNEL_TOKEN="$2"; shift 2 ;;
    --public-url) PUBLIC_URL="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "ERROR: cloudflared is not installed or not on PATH." >&2
  echo "Install: https://github.com/cloudflare/cloudflared/releases/latest" >&2
  exit 1
fi

VENV_DIR="${REPO_ROOT}/worker/.venv"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "Creating Python virtualenv at ${VENV_DIR}..."
  python3 -m venv "${VENV_DIR}"
fi

if [[ -n "${INSTALL_EXTRAS}" ]]; then
  echo "Installing core + selected extras (${INSTALL_EXTRAS})..."
  "${VENV_DIR}/bin/pip" install -r "${REPO_ROOT}/worker/requirements-core.txt"
  IFS=',' read -r -a extras <<< "${INSTALL_EXTRAS}"
  for extra in "${extras[@]}"; do
    req_file="${REPO_ROOT}/worker/requirements-${extra}.txt"
    if [[ -f "${req_file}" ]]; then
      "${VENV_DIR}/bin/pip" install -r "${req_file}"
    else
      echo "WARNING: Unknown extras file skipped: ${req_file}" >&2
    fi
  done
fi

if [[ "${MAX_LOADED_HEAVY_MODELS}" -le 0 ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    MAX_LOADED_HEAVY_MODELS=2
  else
    MAX_LOADED_HEAVY_MODELS=1
  fi
fi

if [[ "${DISABLE_AUTH}" == "true" ]]; then
  API_TOKEN=""
  unset WORKER_API_TOKEN || true
elif [[ -z "${API_TOKEN}" ]]; then
  API_TOKEN="$("${VENV_DIR}/bin/python" -c 'import secrets; print(secrets.token_urlsafe(24))')"
fi

export OFFLINE_MODE=false
export MODELS_DIR
export LANGUAGES_PATH="${REPO_ROOT}/config/languages.json"
export ENGINES_PATH
export CORS_ORIGINS
export MAX_UPLOAD_MB
export MAX_LOADED_HEAVY_MODELS
export MAX_CONCURRENT_WS
if [[ -n "${API_TOKEN}" ]]; then
  export WORKER_API_TOKEN="${API_TOKEN}"
fi

WORKER_LOG="$(mktemp -t omniasr_worker.XXXXXX.log)"
TUNNEL_LOG="$(mktemp -t omniasr_cloudflared.XXXXXX.log)"
WORKER_PID=""
CF_PID=""

cleanup() {
  if [[ -n "${CF_PID}" ]] && kill -0 "${CF_PID}" 2>/dev/null; then
    kill "${CF_PID}" 2>/dev/null || true
    wait "${CF_PID}" 2>/dev/null || true
    echo "Stopped cloudflared."
  fi
  if [[ -n "${WORKER_PID}" ]] && kill -0 "${WORKER_PID}" 2>/dev/null; then
    kill "${WORKER_PID}" 2>/dev/null || true
    wait "${WORKER_PID}" 2>/dev/null || true
    echo "Stopped uvicorn worker."
  fi
  rm -f "${WORKER_LOG}" "${TUNNEL_LOG}"
}
trap cleanup EXIT INT TERM

echo "Starting OmniASR worker at http://${HOST}:${PORT} (max_loaded_heavy_models=${MAX_LOADED_HEAVY_MODELS}, cors=${CORS_ORIGINS})..."
(
  cd "${REPO_ROOT}/worker"
  exec "${VENV_DIR}/bin/python" -m uvicorn app.main:app \
    --host "${HOST}" --port "${PORT}" \
    --ws-ping-interval 20 --ws-ping-timeout 20
) >"${WORKER_LOG}" 2>&1 &
WORKER_PID=$!

HEALTHY=false
for _ in $(seq 1 45); do
  if ! kill -0 "${WORKER_PID}" 2>/dev/null; then
    break
  fi
  if "${VENV_DIR}/bin/python" -c "
import urllib.request
hdr = {'Authorization': 'Bearer ${API_TOKEN}'} if '${API_TOKEN}' else {}
req = urllib.request.Request('http://${HOST}:${PORT}/api/health', headers=hdr)
with urllib.request.urlopen(req, timeout=3) as r:
    assert r.status == 200
" 2>/dev/null; then
    HEALTHY=true
    break
  fi
  sleep 1
done

if [[ "${HEALTHY}" != "true" ]]; then
  tail -n 40 "${WORKER_LOG}" >&2 || true
  echo "ERROR: Worker failed to pass /api/health within 45 seconds." >&2
  exit 1
fi

if [[ -n "${TUNNEL_TOKEN}" ]]; then
  echo "Starting Cloudflare Named Tunnel (CLOUDFLARE_TUNNEL_TOKEN)..."
  cloudflared tunnel --no-autoupdate run --token "${TUNNEL_TOKEN}" >"${TUNNEL_LOG}" 2>&1 &
  CF_PID=$!
  TUNNEL_URL="${PUBLIC_URL}"
else
  echo "Starting Cloudflare Quick Tunnel..."
  cloudflared tunnel --url "http://${HOST}:${PORT}" --no-autoupdate >"${TUNNEL_LOG}" 2>&1 &
  CF_PID=$!
  TUNNEL_URL=""
  for _ in $(seq 1 30); do
    if ! kill -0 "${CF_PID}" 2>/dev/null; then
      break
    fi
    if match="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "${TUNNEL_LOG}" | head -n 1)"; then
      TUNNEL_URL="${match}"
      break
    fi
    sleep 1
  done
  if [[ -z "${TUNNEL_URL}" ]]; then
    tail -n 40 "${TUNNEL_LOG}" >&2 || true
    echo "ERROR: Timed out waiting for trycloudflare.com URL." >&2
    exit 1
  fi
fi

UI_BASE="${DEMO_UI_URL%/}"
echo "========================================================================"
echo "OmniASR Local Demo Tunnel is LIVE"
if [[ -n "${TUNNEL_URL}" ]]; then
  ENCODED_URL="$("${VENV_DIR}/bin/python" -c "import urllib.parse, sys; print(urllib.parse.quote(sys.argv[1], safe=''))" "${TUNNEL_URL}")"
  echo "  1-Click UI Link (no token in URL): ${UI_BASE}/?worker=${ENCODED_URL}"
  echo "  Tunnel URL:                        ${TUNNEL_URL}"
else
  echo "  Named Tunnel running (route configured in Cloudflare Zero Trust)."
fi
if [[ -n "${API_TOKEN}" ]]; then
  echo "  Bearer Token (paste separately):   ${API_TOKEN}"
else
  echo "  Bearer Token:                      (disabled)"
fi
echo "  CORS Allowed Origins:              ${CORS_ORIGINS}"
echo "------------------------------------------------------------------------"
echo "Press Ctrl+C to stop both the worker and Cloudflare tunnel."
echo "========================================================================"

wait -n "${WORKER_PID}" "${CF_PID}"
