# ЛР: исследование качества RAG (Ollama + PostgreSQL/pgvector)

Задание преподавателя: [`teacher/Лабораторная_RAG_качество_для_студентов.docx`](teacher/).
Отчёт с выводами: **[REPORT.md](REPORT.md)**. Сценарий защиты: **[DEMO.md](DEMO.md)**.

## Быстрый старт (новая машина)

Нужно: Docker Desktop (запущен), Python 3.12, git.

```powershell
git clone https://github.com/Yash1x/ml-labs.git
cd ml-labs\lab-rag
powershell -ExecutionPolicy Bypass -File setup.ps1
```

Скрипт поднимает контейнеры, качает образы и модели (~10–12 ГБ, на диске ~22 ГБ), создаёт таблицу, ставит зависимости, индексирует `docs/` и задаёт проверочный вопрос. Повторный запуск безопасен.

## Стек

| Компонент | Что | Где |
|---|---|---|
| LLM | qwen3.5:4b (Q4_K_M), `think=false`, `temperature=0` | Ollama, GPU |
| Embedding | bge-m3 (1024, контекст 8192) | Ollama, CPU (`num_gpu=0`) |
| Векторная БД | PostgreSQL 16 + pgvector, таблица `documents` | Docker `rag-postgres` |
| UI | Open WebUI, облегчённый ([webui.env](webui.env)) | Docker `open-webui`, :3000 |

## Файлы

| Файл | Что делает |
|---|---|
| `init_rag.sql` | расширение vector + таблица `documents` (VECTOR(1024)) |
| `create_rag_lab.py` | нарезка на чанки (слова, chunk_size/overlap) + эмбеддинги + запись в БД |
| `rag_answer_lab.py` | вопрос → эмбеддинг → Top-K по косинусному расстоянию → промпт → qwen → ответ + источники |
| `questions.py` | 16 контрольных вопросов (ключевые слова + документ-источник) и 5 вопросов без ответа |
| `evaluate_rag.py` | прогон вопросов: keyword_score, Recall@K, MRR, отказы/галлюцинации, время |
| `run_experiments.py` | все эксперименты: chunk_size, overlap, Top-K → `results/` |
| `setup.ps1`, `webui.env` | развёртывание на новой машине |
| `docs/` | 7 статей Википедии по ML (~10 800 слов) |
| `results/` | `summary.md`, `summary.csv`, `runs/*.csv` (ответы по каждому вопросу) |
| `teacher/` | исходники преподавателя без изменений |

## Команды

```powershell
python create_rag_lab.py docs 800 200     # переиндексировать всю папку
python rag_answer_lab.py                  # один вопрос, покажет Top-K чанки, ответ и источники
python evaluate_rag.py 3                  # прогон всех вопросов при Top-K=3 (~1.5 мин)
python evaluate_rag.py                    # Top-K = 1, 3, 5, 10
python run_experiments.py                 # все эксперименты (~40 мин), продолжает с места сбоя
```

## Отличия от исходников преподавателя

- **bge-m3 вместо nomic-embed-text.** nomic: ~6.7 токена на русское слово при лимите 2048 → чанк 400+ слов не помещается (HTTP 500). bge-m3: ~1.9 токена/слово, лимит 8192. Размерность 768 → 1024.
- **Без индекса ivfflat.** Индекс, созданный на пустой таблице, теряет результаты; на десятках чанков точный перебор занимает миллисекунды.
- **`num_batch=8192`, `truncate=false`** для эмбеддингов: иначе Ollama молча режет вход до 2048 токенов.
- **qwen: `think=false`, `temperature=0`, адаптивный `num_ctx`** (16384, для огромных промптов 32768).
- **Метрики сверх keyword_score:** Recall@K, MRR, корректные/ложные отказы, токены промпта, время поиска и LLM отдельно.
- **Повтор запросов к Ollama** при сбое и продолжение экспериментов с места остановки.
