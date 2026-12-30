# Multi-stage Linux offline image for OmniASR (serves built frontend/dist + FastAPI worker)
# Build from repository root:
#   docker build -f worker/Dockerfile -t omniasr-worker:offline .

FROM node:22-slim AS frontend-builder

WORKDIR /build
COPY config/ ./config/
COPY frontend/package*.json ./frontend/

WORKDIR /build/frontend
RUN if [ -f package-lock.json ]; then npm ci; else npm install; fi

COPY frontend/ ./
ARG VITE_TINYASR_ASSET_BASE=/tinyasr/
ENV VITE_TINYASR_ASSET_BASE=${VITE_TINYASR_ASSET_BASE}
RUN npm run build

FROM python:3.11-slim AS runtime

ARG INSTALL_FUNASR=false
ARG INSTALL_WHISPER=false
ARG INSTALL_TINYASR=false
ARG INSTALL_OPENCC=false

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OFFLINE_MODE=true \
    HF_HUB_OFFLINE=1 \
    MODELSCOPE_OFFLINE=1 \
    MODELS_DIR=/models \
    LANGUAGES_PATH=/app/config/languages.json \
    ENGINES_PATH=/app/config/engines.example.yaml \
    SERVE_FRONTEND_DIST=/app/frontend/dist \
    HOST=0.0.0.0 \
    PORT=8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY worker/requirements-*.txt ./worker/

RUN pip install --upgrade pip \
    && pip install -r /app/worker/requirements-core.txt \
    && if [ "$INSTALL_FUNASR" = "true" ]; then pip install -r /app/worker/requirements-funasr.txt; fi \
    && if [ "$INSTALL_WHISPER" = "true" ]; then pip install -r /app/worker/requirements-whisper.txt; fi \
    && if [ "$INSTALL_TINYASR" = "true" ]; then pip install -r /app/worker/requirements-tinyasr.txt; fi \
    && if [ "$INSTALL_OPENCC" = "true" ]; then pip install -r /app/worker/requirements-opencc.txt; fi

COPY config/ ./config/
COPY worker/pyproject.toml ./worker/pyproject.toml
COPY worker/app/ ./worker/app/
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

WORKDIR /app/worker
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
