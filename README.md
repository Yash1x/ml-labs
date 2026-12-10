# ml-labs

Лабораторные по курсу «Машинное обучение» (Ярышев Владимир, 831-73).
Всё работает внутри **Open WebUI** (наш форк): слева блок «Лабораторные», каждая лаба — отдельная вкладка-чат.

| № | Вкладка | Как устроено | Статус |
|---|---|---|---|
| 1 | Лаба 1 · RAG | bge-m3 → pgvector → qwen3.5:4b, ответ с источниками и найденными фрагментами | ✅ |
| 2 | Лаба 2 · Голос | микрофон / режим звонка → Whisper → RAG (короткий ответ) → F5-TTS (русский) | ✅ |
| 3 | Лаба 3 · Зрение | картинка + вопрос → YOLO11n → ответ qwen, проверенный по детекциям, + картинка с рамками | ✅ |
| 4 | Лаба 4 · Аватар | вопрос → RAG (короткий ответ) → F5-TTS моим голосом → Wav2Lip по видео лица → MP4 в чате | ✅ [lab-avatar/README.md](lab-avatar/README.md) |
| 5 | Курсовая | классификация товаров по ТН ВЭД — отдельная репа [tnved-classification](https://github.com/Yash1x/tnved-classification), вкладка открывает Streamlit :8501 | ✅ |

Шпаргалка для сдачи (что за задание, стек, модели, что показывать): [ШПАРГАЛКА.md](ШПАРГАЛКА.md).

## Архитектура

```
браузер :3000 ── Open WebUI (форк Yash1x/open-webui, ветка labs: вкладки лаб, режим лабы)
                    │ лабы видны как модели OpenAI-совместимого API
                    ▼
                 labs-api :8000   (labs-api/app: main.py — RAG, голос, аватар; vision.py — зрение)
                    ├── ollama :11434        qwen3.5:4b, целиком на GPU (num_gpu=999)
                    ├── ollama-embed         bge-m3 на CPU (отдельный сервер, чтобы не выталкивать qwen)
                    ├── rag-postgres :5432   pgvector, таблица documents (51 чанк: 400 слов, перекрытие 200)
                    └── models/yolo11n.onnx  (CPU)
                 speech :9000   (speech/app.py) — STT/TTS для Open WebUI и видео для аватара
                    ├── faster-whisper small (CPU)
                    ├── F5-TTS, чекпоинт Misha24-10/F5-TTS_RUSSIAN, голос — speech/voices/default.*
                    └── Wav2Lip + S3FD (speech/avatar.py, код модели — speech/wav2lip/), видео лица — media/face_raw.mp4
```

**Видеопамять 4 ГБ (ноутбук, RTX 3050).** qwen3.5:4b занимает ≈3,7 ГБ, поэтому GPU делится по очереди:
speech перед синтезом выгружает qwen из Ollama (`keep_alive=0`), переносит F5-TTS/Wav2Lip на GPU,
после ответа возвращает их в ОЗУ и чистит кэш CUDA. Следующий текстовый вопрос снова загружает qwen (≈6 с).

## Запуск

На ноутбуке: ярлык **«ML-лабы — запуск»** на рабочем столе (`scripts/start-labs.ps1`) — Docker, контейнеры,
курсовая, прогрев моделей, браузер. Остановить — «ML-лабы — стоп».

С нуля:

```powershell
git clone https://github.com/Yash1x/ml-labs.git
cd ml-labs
git clone -b labs https://github.com/Yash1x/open-webui.git webui     # форк интерфейса
powershell -ExecutionPolicy Bypass -File scripts\export_yolo.ps1    # веса YOLO11n → labs-api\models
docker compose up -d --build                                       # первый раз ~30–60 мин
docker exec ollama ollama pull qwen3.5:4b
docker exec ollama ollama pull bge-m3
docker exec labs-api python /app/lab-rag/create_rag_lab.py /app/lab-rag/docs 400 200   # индексация
```

Open WebUI: http://localhost:3000 (без логина). Голос и видео лица берутся из `media/` (`voice_raw.ogg`, `face_raw.mp4`):
speech при старте сам делает `speech/voices/default.wav`; текст записи — `speech/voices/default.txt`.

Требования: Docker Desktop с NVIDIA GPU (проверено на RTX 3050 Laptop 4 ГБ и RTX 2060 6 ГБ),
WSL ≥ 11 ГБ памяти (`%USERPROFILE%\.wslconfig`: `memory=11GB`, `swap=8GB`).

## Где что

| Папка | Что |
|---|---|
| `lab-rag/` | лаба 1 как самостоятельная работа: эксперименты, отчёт `REPORT.md`, сценарий `ЗАЩИТА.md` |
| `labs-api/` | сервис со всеми лабами (OpenAI-совместимый) |
| `speech/` | распознавание и синтез речи, аватар (Wav2Lip); свой голос — `speech/voices/default.wav` + `.txt` |
| `lab-avatar/` | лаба 4: как устроен аватар |
| `media/` | мой голос (`voice_raw.ogg`) и видео лица (`face_raw.mp4`) |
| `scripts/` | запуск/остановка всех лаб, экспорт YOLO11n в ONNX |
| `webui.env` | настройки Open WebUI: только лабы в списке моделей, без лишних функций, STT/TTS → speech |
| `webui/` | клон форка Open WebUI (в git этого репо не входит) |