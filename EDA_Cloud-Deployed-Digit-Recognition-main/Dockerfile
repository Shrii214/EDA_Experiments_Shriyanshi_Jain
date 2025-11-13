# Dockerfile
FROM python:3.10-slim-bullseye


ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PORT=8080

# System libs for Pillow/TensorFlow image ops
RUN apt-get update && apt-get install -y --no-install-recommends \
    libjpeg62-turbo libpng16-16 libglib2.0-0 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install runtime deps
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy inference app + model
COPY service/ service/
COPY models/ models/

# Non-root user for security
RUN useradd -m appuser
USER appuser

EXPOSE 8080

# Optional local-health check (Cloud Run has its own health probing)
# HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
#   CMD curl -fsS http://127.0.0.1:${PORT}/health || exit 1

# Cloud Run expects server listening on $PORT (default 8080)
CMD exec uvicorn service.app:app --host 0.0.0.0 --port ${PORT}
