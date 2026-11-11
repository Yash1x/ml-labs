import os
import sys

import psycopg2

from rag_answer_lab import DB_CONFIG, get_embedding, to_pgvector


def chunk_text(text: str, chunk_size=800, overlap=200):
    """
    Простое разбиение текста по словам.

    chunk_size — количество слов в чанке
    overlap    — количество слов, повторяющихся между соседними чанками
    """
    words = text.replace("\n", " ").split()

    if overlap >= chunk_size:
        raise ValueError("overlap должен быть меньше chunk_size")

    start = 0
    chunk_number = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if chunk.strip():
            yield chunk_number, chunk
            chunk_number += 1

        if end == len(words):
            break

        start = end - overlap


def clear_document(title: str):
    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE title = %s", (title,))


def clear_all():
    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE documents RESTART IDENTITY")


def index_document(title: str, content: str, chunk_size=800, overlap=200, verbose=True):
    clear_document(title)

    chunks = list(chunk_text(content, chunk_size, overlap))

    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            for chunk_number, chunk in chunks:
                cur.execute(
                    """
                    INSERT INTO documents
                        (title, content, chunk_number, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    (title, chunk, chunk_number, to_pgvector(get_embedding(chunk))),
                )

    if verbose:
        print(f"Документ: {title} | чанков: {len(chunks)} | "
              f"chunk_size={chunk_size}, overlap={overlap}")
    return len(chunks)


def read_text_file(filename: str):
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()


def title_of(path: str):
    return os.path.splitext(os.path.basename(path))[0]


def index_folder(folder: str, chunk_size=800, overlap=200, verbose=True):
    """Полная переиндексация: очищает таблицу и индексирует все .txt из папки."""
    clear_all()
    total = 0
    for name in sorted(os.listdir(folder)):
        if name.lower().endswith(".txt"):
            path = os.path.join(folder, name)
            total += index_document(title_of(path), read_text_file(path),
                                    chunk_size, overlap, verbose)
    if verbose:
        print(f"Итого чанков в базе: {total}")
    return total


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Использование:\n"
            "python create_rag_lab.py <файл.txt | папка> [chunk_size] [overlap]\n\n"
            "Примеры:\n"
            "python create_rag_lab.py docs 800 200        # переиндексировать всю папку\n"
            "python create_rag_lab.py docs\\lecture.txt 800 200"
        )
        sys.exit(1)

    target = sys.argv[1]
    chunk_size = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 200

    if os.path.isdir(target):
        index_folder(target, chunk_size, overlap)
    elif os.path.exists(target):
        index_document(title_of(target), read_text_file(target), chunk_size, overlap)
    else:
        raise FileNotFoundError(target)
