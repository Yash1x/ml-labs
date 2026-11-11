import psycopg2
import textwrap
import requests

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"   # модель для эмбеддингов, пример
DB_CONFIG = dict(
    host="localhost",
    port=5432,
    dbname="ragdb",
    user="raguser",
    password="password",
)

def get_embedding(text: str):
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text}
    )
    resp.raise_for_status()
    return resp.json()["embedding"]   # список float

def chunk_text(text: str, chunk_size=800, overlap=200):
    """Простой чанкёр без библиотек."""
    text = text.replace("\n", " ")
    words = text.split()
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        yield chunk
        start = end - overlap

def index_document(title: str, content: str):
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    for chunk in chunk_text(content):
        emb = get_embedding(chunk)
        # psycopg2: vector передаём как строку '[1,2,3,...]'
        emb_str = "[" + ",".join(str(x) for x in emb) + "]"
        cur.execute(
            """
            INSERT INTO documents (title, content, embedding)
            VALUES (%s, %s, %s::vector)
            """,
            (title, chunk, emb_str)
        )
    conn.commit()
    cur.close()
    conn.close()

if __name__ == "__main__":
    # Пример: индексируем один документ
    long_text = """
    Здесь твой большой текст лекции, документации, договоров и т.п.
    Можно подставить чтение из файла open('file.txt').read()
    """
    index_document("Моя документация по продукту", long_text)
    print("✅ Документ проиндексирован")
