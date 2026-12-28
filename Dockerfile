# One image for the API and the UI (docker-compose picks the command).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/cache/huggingface

WORKDIR /app

# CPU-only PyTorch first: the default wheel bundles CUDA (~2 GB) that this app never uses.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# Dependencies before code, so a code change doesn't reinstall everything (layer cache).
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY ui ./ui
COPY config ./config
COPY data/manifest.csv ./data/manifest.csv

# Don't run as root.
RUN useradd --create-home --uid 1000 app && mkdir -p /cache && chown -R app /app /cache
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "api.app:build_app", "--factory", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
