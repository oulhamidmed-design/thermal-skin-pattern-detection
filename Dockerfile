# Inference API image (CPU). Train first, then: docker build -t thermal-api .
FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY api ./api
COPY runs/local/model.pt ./model/model.pt
ENV PYTHONPATH=/app/src:/app MODEL_PATH=/app/model/model.pt PYTHONUNBUFFERED=1
USER appuser
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
