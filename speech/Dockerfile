# speech: faster-whisper (STT) + F5-TTS (TTS, русский чекпоинт) + Wav2Lip (аватар), OpenAI-совместимый API.
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
# Всё одним слоем и с фиксированной версией torch: иначе f5-tts тянет другую torch
# вторым слоем и образ раздувается до 20 ГБ. cu124: cuBLAS и cuDNN 9 — и для torch, и для faster-whisper.
RUN printf 'torch==2.5.1\ntorchaudio==2.5.1\n' > /constraints.txt \
 && pip install --no-cache-dir torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124 \
 && PIP_CONSTRAINT=/constraints.txt pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu124 \
      f5-tts faster-whisper fastapi uvicorn python-multipart soundfile num2words \
      opencv-python-headless scipy librosa tqdm requests \
 && rm -rf /root/.cache/pip
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY wav2lip wav2lip
COPY avatar.py app.py ./
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "9000"]
