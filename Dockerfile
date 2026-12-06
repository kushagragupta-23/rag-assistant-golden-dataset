FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user:user pyproject.toml README.md LICENSE ./
COPY --chown=user:user src ./src

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir ".[dense]"

USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONPATH=/app/src

EXPOSE 7860
# Hugging Face Spaces uses 7860; Render, Cloud Run and others pass the port in $PORT.
CMD ["sh", "-c", "uvicorn rag_engine:create_rag_app --factory --host 0.0.0.0 --port ${PORT:-7860}"]
