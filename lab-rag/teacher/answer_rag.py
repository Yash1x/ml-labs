import psycopg2
import requests
from textwrap import shorten

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"   # та же модель эмбеддингов
CHAT_MODEL = "gptoss"              # твоя ollama-модель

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
    return resp.json()["embedding"]

def retrieve_context(question: str, k: int = 5):
    emb = get_embedding(question)
    emb_str = "[" + ",".join(str(x) for x in emb) + "]"

    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    # <-> — оператор расстояния (cosine/euclidean в pgvector)
    cur.execute(
        """
        SELECT title, content
        FROM documents
        ORDER BY embedding <-> %s::vector
        LIMIT %s
        """,
        (emb_str, k)
    )
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows

def build_prompt(question: str, context_rows):
    context_blocks = []
    for title, content in context_rows:
        context_blocks.append(f"### {title}\n{content}\n")
    context_text = "\n".join(context_blocks)

    system = (
        "Ты — ассистент, который отвечает строго на основе контекста. "
        "Если ответа нет в контексте, честно скажи об этом."
    )

    user = f"""
Вопрос пользователя:
{question}

Контекст:
{context_text}
"""

    return system, user

def ask_ollama(system: str, user: str) -> str:
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        }
    )
    resp.raise_for_status()
    data = resp.json()
    # Для /api/chat Ollama возвращает {"message": {"content": "..."}}
    return data["message"]["content"]

def rag_answer(question: str) -> str:
    context_rows = retrieve_context(question, k=5)
    system, user = build_prompt(question, context_rows)
    answer = ask_ollama(system, user)
    return answer

if __name__ == "__main__":
    q = "Объясни, как работает наш продукт и какие у него основные функции."
    answer = rag_answer(q)
    print("Вопрос:", q)
    print("Ответ:\n", answer)
