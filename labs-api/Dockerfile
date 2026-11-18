# Контекст сборки — корень репозитория ml-labs (нужна папка lab-rag).
FROM python:3.12-slim
WORKDIR /app
COPY labs-api/requirements.txt labs-api/requirements.txt
RUN pip install --no-cache-dir -r labs-api/requirements.txt
COPY lab-rag lab-rag
COPY labs-api/app labs-api/app
ENV LAB_RAG_DIR=/app/lab-rag PYTHONUNBUFFERED=1
WORKDIR /app/labs-api/app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
