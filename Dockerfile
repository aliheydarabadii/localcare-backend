FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    LOCALCARE_MODE=local \
    LOCALCARE_DATABASE_URL=sqlite:////data/localcare.db \
    STT_PROVIDER=faster_whisper \
    FASTER_WHISPER_MODEL=large-v3 \
    FASTER_WHISPER_DEVICE=cpu \
    FASTER_WHISPER_COMPUTE_TYPE=int8 \
    FASTER_WHISPER_VAD_FILTER=true \
    FASTER_WHISPER_BEAM_SIZE=5 \
    SAVE_AUDIO_FILES=false \
    MAX_AUDIO_UPLOAD_MB=25 \
    TRIAGE_BUNDLE_PATH=/app/triage_model_bundle.joblib

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ffmpeg \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

COPY app ./app
COPY scripts ./scripts
COPY docs ./docs
COPY triage_model_bundle.joblib ./triage_model_bundle.joblib

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /data /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /data /home/appuser/.cache

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
