FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY support_rag ./support_rag
COPY corpus ./corpus

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
  CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '8000'))"
ENV PORT=8000 SERVICE=gateway
CMD ["sh", "-c", "uvicorn support_rag.services.${SERVICE}:app --host 0.0.0.0 --port ${PORT} --workers ${WORKERS:-2}"]
