# MP170 prediction API. Build and run:
#   docker build -t mp170-api:1.0 .
#   docker run -p 8000:8000 mp170-api:1.0
FROM python:3.12-slim

LABEL org.opencontainers.image.title="mp170-api" \
      org.opencontainers.image.description="Jaipur Pharmacy Daily Sales prediction API"

# Don't write .pyc files; print logs straight away (no buffering)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Install the libraries FIRST. Docker caches this layer, so changing our
#    code later does not reinstall everything.
COPY requirements.txt .
#    (longer timeout + retries so a slow network doesn't break the build)
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements.txt

# Non-root user with fixed numeric UID for Kubernetes runAsNonRoot
RUN useradd -u 10001 -r -s /bin/sh appuser

# 2. Then copy the code and the champion model
COPY --chown=10001:10001 app/ app/
COPY --chown=10001:10001 models/model.joblib models/model.joblib

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status==200 else 1)"

USER 10001

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
