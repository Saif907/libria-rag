# =============================================================================
# Libria — Production FastAPI Container for Google Cloud Run
# =============================================================================
# 1. Base Image: Python 3.13 slim (matches local 3.13.1 environment)

FROM python:3.13-slim 

# 2. Performance & Cloud Run Defaults
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# 3. Install curl for container health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 4. Dependency Layer Caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4b. Pre-bake FastEmbed BM25 model into image (avoids runtime network downloads)
ENV FASTEMBED_CACHE_PATH=/app/.fastembed_cache
RUN python -c "from fastembed import SparseTextEmbedding; SparseTextEmbedding(model_name='Qdrant/bm25', cache_dir='/app/.fastembed_cache')"

# 5. Copy Application Source
COPY app/ ./app/

# 6. Security: Non-Root System User (Least Privilege)
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser \
    && chown -R appuser:appgroup /app
USER appuser

# 7. Cloud Run Port Exposure
EXPOSE 8080

# 8. Start Uvicorn with Graceful Signal Handling
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}
