# ml-labs

Лабораторные по курсу «Машинное обучение» (Ярышев Владимир, 831-73).

Итог курса — своё веб-приложение с вкладками, где везде используется своя RAG-модель на своих данных.

| № | Вкладка | Стек | Статус |
|---|---|---|---|
| 1 | Текстовый чат с RAG | Ollama + nomic-embed-text + PostgreSQL/pgvector | 🔨 лаба `lab-rag/` |
| 2 | Голос → голос | Whisper + F5-TTS | ⏳ |
| 3 | Картинка → ответ | YOLO | ⏳ |
| 4 | ИИ-аватар с липсинком | Whisper + RAG + F5-TTS + LatentSync | ⏳ |
| 5 | Курсовая: классификация товаров по ТН ВЭД | TF-IDF / bge-m3 + логрег, Streamlit | 🔨 отдельная репа [tnved-classification](https://github.com/Yash1x/tnved-classification) |

## Структура

```
lab-rag/          RAG + эксперименты с chunk_size / overlap / Top-K
  teacher/        исходники от преподавателя, не трогаем (для сравнения)
  docs/           свои документы для базы знаний (.txt)
  results/        CSV с результатами экспериментов
app/              итоговое приложение с вкладками
reports/          отчёты
```

## Инфраструктура (Docker, на ПК)

| Контейнер | Образ | Порт |
|---|---|---|
| `ollama` | ollama/ollama (GPU) | 11434 |
| `rag-postgres` | pgvector/pgvector:pg16, БД `ragdb`, `raguser`/`password` | 5432 |
| `open-webui` | ghcr.io/open-webui/open-webui:main | 3000 |

```
docker start ollama rag-postgres open-webui
```

Железо: RTX 2060 6 GB, 16 GB RAM. Тяжёлое (LatentSync, крупные LLM) — на ai-server (~20 GB VRAM).
