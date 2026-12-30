#!/usr/bin/env bash
set -euo pipefail

# OmniASR single-command offline runner for Linux (serves UI + FastAPI worker)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

INSTALL_EXTRAS=""
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODELS_DIR="${MODELS_DIR:-${REPO_ROOT}/models}"
ENGINES_PATH="${ENGINES_PATH:-${REPO_ROOT}/config/engines.example.yaml}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --engines-path) ENGINES_PATH="$2"; shift 2 ;;
    --install-extras) INSTALL_EXTRAS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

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

DIST_DIR="${REPO_ROOT}/frontend/dist"
if [[ ! -d "${DIST_DIR}" ]]; then
  echo "WARNING: ${DIST_DIR} not found. Build the frontend first (npm --prefix frontend run build)." >&2
fi

export OFFLINE_MODE=true
export HF_HUB_OFFLINE=1
export MODELSCOPE_OFFLINE=1
export MODELS_DIR
export LANGUAGES_PATH="${REPO_ROOT}/config/languages.json"
export ENGINES_PATH
export SERVE_FRONTEND_DIST="${DIST_DIR}"

echo "Starting OmniASR offline worker at http://${HOST}:${PORT} (models: ${MODELS_DIR})"
cd "${REPO_ROOT}/worker"
exec "${VENV_DIR}/bin/python" -m uvicorn app.main:app --host "${HOST}" --port "${PORT}"
