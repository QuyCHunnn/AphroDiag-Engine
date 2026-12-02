FROM python:3.11-slim-bookworm AS cpu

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
COPY deploy/*.toml ./deploy/
RUN uv sync --locked --no-dev --extra translate --extra asr --extra vieneu \
    && useradd --uid 10001 --create-home --home-dir /var/lib/jellydub jellydub \
    && mkdir -p /var/lib/jellydub/data /var/lib/jellydub/models /var/lib/jellydub/cache \
    && chown -R jellydub:jellydub /var/lib/jellydub
USER jellydub
EXPOSE 8770
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import json, urllib.request; r=json.load(urllib.request.urlopen('http://127.0.0.1:8770/api/health', timeout=8)); assert r['ready']"
CMD ["jellydub", "web", "--public", "--host", "0.0.0.0", "--port", "8770", "--data-dir", "/var/lib/jellydub/data", "--config", "/app/deploy/coolify.toml"]

FROM cpu AS nvidia
USER root
RUN UV_LINK_MODE=hardlink uv pip install --python /app/.venv/bin/python --reinstall torch==2.14.1 \
    --index-url https://download.pytorch.org/whl/cu126 \
    && uv pip install --python /app/.venv/bin/python 'nvidia-cublas-cu12>=12,<13' 'nvidia-cudnn-cu12>=9,<10'
ENV JELLYDUB_GPU_VENDOR=nvidia \
    LD_LIBRARY_PATH=/app/.venv/lib/python3.11/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.11/site-packages/nvidia/cudnn/lib \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
USER jellydub
CMD ["python", "-m", "jellydub.gpu"]

FROM cpu AS amd
USER root
RUN UV_LINK_MODE=hardlink uv pip install --python /app/.venv/bin/python --reinstall torch==2.14.1 \
    --index-url https://download.pytorch.org/whl/rocm7.2 \
    && apt-get update && apt-get install -y --no-install-recommends mesa-va-drivers \
    && rm -rf /var/lib/apt/lists/*
ENV JELLYDUB_GPU_VENDOR=amd VIENEU_FUSED_FRAME=0
USER jellydub
CMD ["python", "-m", "jellydub.gpu"]

FROM cpu AS intel
USER root
RUN uv pip install --python /app/.venv/bin/python \
    'optimum-intel[openvino]>=2.1,<2.2' 'openvino>=2026.4.1,<2027' 'onnx>=1.17,<2' \
    && apt-get update && apt-get install -y --no-install-recommends \
    intel-opencl-icd intel-media-va-driver \
    && rm -rf /var/lib/apt/lists/*
ENV JELLYDUB_GPU_VENDOR=intel
USER jellydub
CMD ["python", "-m", "jellydub.gpu"]

# Default image requires GPU. CPU remains an explicit --target cpu opt-in.
FROM nvidia AS runtime
