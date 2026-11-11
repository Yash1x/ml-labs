# ЛР: исследование качества RAG (Ollama + PostgreSQL/pgvector)

Задание: `teacher/Лабораторная_RAG_качество_для_студентов.docx`.

## Чек-лист

**Инфраструктура**
- [ ] `docker start ollama rag-postgres open-webui`, `curl http://localhost:11434/api/tags`
- [ ] Модели: `nomic-embed-text` + чат-модель, которая влезает в 6 GB
- [ ] `init_rag.sql` выполнен, таблица `documents` есть
- [ ] venv + `pip install -r requirements.txt`

**Данные**
- [ ] ≥ 3 документа по ML в `docs/` (.txt, UTF-8)
- [ ] ≥ 15 вопросов с известным ответом + ключевые слова
- [ ] ≥ 5 вопросов, ответа на которые в документах нет

**Эксперименты** (результаты → `results/`)
- [ ] chunk_size = 400 / 800 / 1200 (overlap = 200, K = 5)
- [ ] overlap = 50 / 100 / 200
- [ ] Top-K = 1 / 3 / 5 / 10, время ответа
- [ ] Вопросы без ответа: корректные отказы / галлюцинации
- [ ] Итоговая таблица + выводы

**На «5»** (минимум одно): Recall@K / MRR, hybrid search, reranking, источники в ответе, свой веб-интерфейс, подключение к Open WebUI.

## Запуск (PowerShell)

```powershell
cd lab-rag
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

Get-Content init_rag.sql | docker exec -i rag-postgres psql -U raguser -d ragdb

python create_rag_lab.py docs\<файл>.txt 800 200
python rag_answer_lab.py
python evaluate_rag.py
```

Посмотреть чанки в базе:

```powershell
docker exec -it rag-postgres psql -U raguser -d ragdb -c "SELECT title, chunk_number, left(content, 80) FROM documents;"
```
