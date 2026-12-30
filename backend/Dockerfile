FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/models/riskgate_model.joblib \
    CHROMA_MODEL_DIR=/home/appuser/.cache/chroma/onnx_models

WORKDIR /app

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app /models "$CHROMA_MODEL_DIR" \
    && chown -R appuser:appuser /app /models /home/appuser/.cache

# Install dependencies before copying code for better layer caching.
COPY backend/requirements.txt backend/requirements-rag.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-rag.txt

USER appuser

# Download and extract the Chroma embedding model in its own cached layer before any app code.
RUN python -c "import os; from pathlib import Path; from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2; ONNXMiniLM_L6_V2.DOWNLOAD_PATH = Path(os.environ['CHROMA_MODEL_DIR']) / 'all-MiniLM-L6-v2'; ONNXMiniLM_L6_V2()(['warmup'])" \
    && rm -f "$CHROMA_MODEL_DIR/all-MiniLM-L6-v2/onnx.tar.gz"

# Build the local RAG vector store in a layer depending only on rag_index.py and rag_docs/.
COPY --chown=appuser:appuser backend/rag_index.py ./
COPY --chown=appuser:appuser backend/rag_docs/ ./rag_docs/
RUN python rag_index.py --build

# Copy model bundle and the rest of the application code last.
COPY --chown=appuser:appuser models/riskgate_model.joblib /models/riskgate_model.joblib
COPY --chown=appuser:appuser backend/ /app/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
