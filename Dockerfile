FROM python:3.11-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg fonts-dejavu-core libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    HOME=/var/lib/jellydub XDG_CACHE_HOME=/var/lib/jellydub/cache \
    JELLYDUB_CACHE_DIR=/var/lib/jellydub/models \
    HF_HOME=/var/lib/jellydub/models/huggingface
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project --extra translate --extra asr --extra vieneu
COPY src ./src
COPY web ./web
COPY deploy/coolify.toml ./deploy/coolify.toml
RUN uv sync --locked --no-dev --extra translate --extra asr --extra vieneu \
    && useradd --uid 10001 --create-home --home-dir /var/lib/jellydub jellydub \
    && mkdir -p /var/lib/jellydub/data /var/lib/jellydub/models /var/lib/jellydub/cache \
    && chown -R jellydub:jellydub /var/lib/jellydub
USER jellydub
EXPOSE 8770
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import json, urllib.request; r=json.load(urllib.request.urlopen('http://127.0.0.1:8770/api/health', timeout=8)); assert r['ready']"
CMD ["jellydub", "web", "--public", "--host", "0.0.0.0", "--port", "8770", "--data-dir", "/var/lib/jellydub/data", "--config", "/app/deploy/coolify.toml"]
