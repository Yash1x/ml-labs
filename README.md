# ml-labs

Лабораторные по курсу «Машинное обучение» (Ярышев Владимир, 831-73).
Всё работает внутри **Open WebUI** (наш форк): слева блок «Лабораторные», каждая лаба — отдельная вкладка-чат.

| № | Вкладка | Как устроено | Статус |
|---|---|---|---|
| 1 | Лаба 1 · RAG | bge-m3 → pgvector → qwen3.5:4b, ответ с источниками и найденными фрагментами | ✅ |
| 2 | Лаба 2 · Голос | микрофон / режим звонка → Whisper → RAG (короткий ответ) → F5-TTS (русский) | ✅ |
| 3 | Лаба 3 · Зрение | картинка + вопрос → YOLO11n → ответ qwen, проверенный по детекциям, + картинка с рамками | ✅ |
| 4 | Лаба 4 · Аватар | Whisper → RAG → F5-TTS → липсинк по видео лица | 📝 план: [lab-avatar/PLAN.md](lab-avatar/PLAN.md) |
| 5 | Курсовая | классификация товаров по ТН ВЭД — отдельная репа [tnved-classification](https://github.com/Yash1x/tnved-classification) | 🔨 |

## Архитектура

```
браузер :3000 ── Open WebUI (форк Yash1x/open-webui, ветка labs: вкладки лаб, режим лабы)
                    │ лабы видны как модели OpenAI-совместимого API
                    ▼
                 labs-api :8000   (labs-api/app: main.py — RAG и голос, vision.py — зрение)
                    ├── ollama :11434   qwen3.5:4b (GPU), bge-m3
                    ├── rag-postgres :5432   pgvector, таблица documents
                    └── models/yolo11n.onnx
                 speech :9000   (speech/app.py) — Open WebUI ходит сюда за STT/TTS
                    ├── faster-whisper small (CPU)
                    └── F5-TTS, чекпоинт Misha24-10/F5-TTS_RUSSIAN (GPU)
```

## Запуск

```powershell
git clone https://github.com/Yash1x/ml-labs.git
cd ml-labs
git clone -b labs https://github.com/Yash1x/open-webui.git webui     # форк интерфейса
powershell -ExecutionPolicy Bypass -File scripts\export_yolo.ps1    # веса YOLO11n → labs-api\models
docker compose up -d --build                                       # первый раз ~30–60 мин (образы ~15 ГБ)
```

Open WebUI: http://localhost:3000 (без логина). Документы для RAG индексируются как в `lab-rag` (`lab-rag/README.md`).

Требования: Docker Desktop с NVIDIA GPU (проверено на RTX 2060 6 ГБ), WSL ≥ 12 ГБ памяти (`%USERPROFILE%\.wslconfig`).

## Где что

| Папка | Что |
|---|---|
| `lab-rag/` | лаба 1 как самостоятельная работа: эксперименты, отчёт `REPORT.md`, сценарий `ЗАЩИТА.md` |
| `labs-api/` | сервис со всеми лабами (OpenAI-совместимый) |
| `speech/` | распознавание и синтез речи; свой голос — `speech/voices/default.wav` + `.txt` |
| `lab-avatar/` | план лабы 4 |
| `scripts/` | экспорт YOLO11n в ONNX |
| `webui.env` | настройки Open WebUI: только лабы в списке моделей, без лишних функций, STT/TTS → speech |
| `webui/` | клон форка Open WebUI (в git этого репо не входит) |