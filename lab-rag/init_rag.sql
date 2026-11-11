CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS documents;

-- Размерность = размерность embedding-модели.
-- bge-m3 -> 1024 (nomic-embed-text был бы 768).
CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    chunk_number INTEGER NOT NULL,
    embedding VECTOR(1024)
);

-- Индекс ivfflat намеренно НЕ создаётся.
-- ivfflat делит векторы на lists кластеров (k-means) в момент CREATE INDEX.
-- На пустой таблице кластеры строятся «вслепую», а при малом числе чанков
-- (десятки–сотни) поиск по одному кластеру возвращает меньше Top-K строк
-- и теряет релевантные чанки (low recall). Точный перебор по нескольким
-- сотням векторов занимает миллисекунды, поэтому индекс здесь не нужен.
-- Для больших баз индекс создают ПОСЛЕ загрузки данных, например:
--   CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops);
