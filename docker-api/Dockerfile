FROM python:3.15.2-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    MODEL_DIR=/artifacts

COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY api.py .

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
