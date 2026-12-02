FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY shopsense/ shopsense/
COPY app/ app/
# train first so models/shopsense.joblib exists before building
COPY models/ models/

ENV LLM_PROVIDER=mock
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
