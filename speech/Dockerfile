# speech: faster-whisper + F5-TTS (русский чекпоинт) с OpenAI-совместимым API.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
# torch с CUDA 12.4; его пакеты nvidia-* (cuBLAS, cuDNN 9) нужны и faster-whisper (ctranslate2) на GPU
RUN pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
RUN pip install --no-cache-dir f5-tts faster-whisper fastapi uvicorn python-multipart soundfile
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib \
    PYTHONUNBUFFERED=1
RUN pip install --no-cache-dir num2words
WORKDIR /app
COPY app.py .
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9000"]