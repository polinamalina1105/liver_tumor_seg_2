FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY server/requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY server/server.py server/ensemble_backend.py ./
COPY server/weights ./weights

RUN mkdir -p /app/data /app/data_temp

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
