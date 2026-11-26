# MP170 prediction API. Build and run:
#   docker build -t mp170-api:1.0 .
#   docker run -p 8000:8000 mp170-api:1.0
FROM python:3.12-slim

# Don't write .pyc files; print logs straight away (no buffering)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1. Install the libraries FIRST. Docker caches this layer, so changing our
#    code later does not reinstall everything.
COPY requirements.txt .
#    (longer timeout + retries so a slow network doesn't break the build)
RUN pip install --no-cache-dir --default-timeout=120 --retries 10 -r requirements.txt

# 2. Then copy the code and the champion model
COPY app/ app/
COPY models/model.joblib models/model.joblib

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
