FROM python:3.11.9-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    APP_REPO_ROOT=/app

COPY services/agent_app/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Предзагрузка весов ONNX-модели мультиязычных эмбеддингов в образ для быстрого и воспроизводимого старта
RUN mkdir -p /app/.cache/fastembed && \
    python -c "from fastembed import TextEmbedding; list(TextEmbedding('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2').embed(['warmup']))"

COPY configs /app/configs
COPY data /app/data
COPY services/agent_app/app /app/app

EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
