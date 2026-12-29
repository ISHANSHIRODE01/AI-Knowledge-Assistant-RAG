FROM node:22-bookworm-slim AS frontend
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
ARG REACT_APP_API_URL=/api/v1
ENV REACT_APP_API_URL=$REACT_APP_API_URL
RUN npm run build

FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    ENABLE_RERANKER=false \
    STATIC_DIR=/app/frontend-build \
    BUNDLED_INDEX_PATH=/app/bundled-index \
    HF_HOME=/app/model-cache
COPY backend/requirements.txt backend/requirements-base.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r requirements.txt
COPY backend/ backend/
COPY scripts/build_vector_db.py scripts/build_vector_db.py
COPY fixtures/ fixtures/
RUN OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_DISABLE_XET=1 \
    python -m scripts.build_vector_db --source fixtures/arxiv-showcase-v1.json \
    --include fixtures/acl-abstracts-v1.json --include fixtures/acl-fulltext-v1.json --output /app/bundled-index
ENV EMBEDDINGS_LOCAL_ONLY=true
COPY --from=frontend /app/build /app/frontend-build
RUN useradd --create-home appuser && mkdir -p /app/data && \
    chown -R appuser:appuser /app/data /app/model-cache
USER appuser
EXPOSE 8000
CMD ["sh", "-c", "exec python -m uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
