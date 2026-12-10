import os
import time

import psycopg2
import requests

# Адреса можно переопределить переменными окружения (так их задаёт labs-api в Docker).
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
# Эмбеддинги — в отдельном Ollama только на CPU (ollama-embed в docker-compose): в одном сервере
# qwen (GPU) и bge-m3 (CPU) выталкивали друг друга, и каждый вопрос шёл 50 с вместо 5.
EMBED_URL = os.getenv("OLLAMA_EMBED_URL", OLLAMA_URL)

# Embedding-модель. nomic-embed-text не подходит для русского текста:
# его словарь английский, ~6.7 токена на русское слово, лимит 2048 токенов,
# поэтому чанк в 400+ слов в него не помещается (HTTP 500).
# bge-m3 — мультиязычная, ~1.9 токена на слово, контекст 8192, размерность 1024.
EMBED_MODEL = "bge-m3"
# num_gpu=0 -> bge-m3 считается на CPU. На 6 ГБ VRAM qwen и bge-m3 вместе не помещаются,
# и Ollama на каждом вопросе выгружала/загружала модели (x5 ко времени, а потом падала).
EMBED_OPTIONS = {"num_ctx": 8192, "num_batch": 8192, "num_gpu": 0}

CHAT_MODEL = "qwen3.5:4b"
CHAT_OPTIONS = {
    "temperature": 0,     # детерминированные ответы -> воспроизводимый эксперимент
}
# На ноутбуке (4 ГБ VRAM) Ollama из осторожности держит 40 % слоёв qwen на CPU (7 ток/с).
# LLM_NUM_GPU=999 заставляет положить все слои на GPU (влезает: ~3,7 ГБ, 40 ток/с).
# Все вызовы qwen должны идти с одинаковыми num_ctx/num_gpu, иначе Ollama перезагружает модель.
if os.getenv("LLM_NUM_GPU"):
    CHAT_OPTIONS["num_gpu"] = int(os.getenv("LLM_NUM_GPU"))
# Окно контекста LLM. 16384 токенов целиком помещается в 6 ГБ VRAM вместе с bge-m3.
# Если промпт больше (Top-K=10 при chunk_size=1200 ~ 20k токенов), берём 32768:
# иначе Ollama молча обрежет начало промпта. Цена — часть модели уходит на CPU.
NUM_CTX_DEFAULT = int(os.getenv("LLM_NUM_CTX", "16384"))   # ноутбук: 8192
NUM_CTX_LARGE = 32768
# Оценка с запасом. Было 4.5 (средний замер) — и в эксперименте 1200/200/K=10 один промпт
# (~17k токенов) оценился как <16k, Ollama молча обрезала начало (осталось 8194 токена),
# самый релевантный чанк выпал, модель отказалась и выдумала ответ. См. REPORT.md.
CHARS_PER_TOKEN = 3.5

REFUSAL_TEXT = "В предоставленном контексте ответа нет."

DB_CONFIG = dict(
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    dbname="ragdb",
    user="raguser",
    password="password",
)


def post_ollama(path: str, payload: dict, timeout: int, attempts: int = 4, base: str = None):
    """POST в Ollama с повтором: если llama-server упал (HTTP 500 / обрыв),
    Ollama поднимает его заново на следующем запросе."""
    for attempt in range(1, attempts + 1):
        try:
            response = requests.post(f"{base or OLLAMA_URL}{path}", json=payload, timeout=timeout)
            if response.status_code < 500:
                response.raise_for_status()
                return response.json()
            error = f"HTTP {response.status_code}: {response.text[:200]}"
        except requests.exceptions.ConnectionError as exc:
            error = str(exc)
        if attempt == attempts:
            raise RuntimeError(f"Ollama {path} не ответила после {attempts} попыток: {error}")
        print(f"  [retry {attempt}] {path}: {error}", flush=True)
        # Не хватило видеопамяти при принудительном num_gpu — дальше пусть Ollama решает сама
        options = payload.get("options") or {}
        if "num_gpu" in options and options["num_gpu"] > 0:
            options.pop("num_gpu")
            CHAT_OPTIONS.pop("num_gpu", None)
            print("  num_gpu убран: модель не поместилась целиком в видеопамять", flush=True)
            continue
        time.sleep(10 * attempt)


def get_embedding(text: str):
    data = post_ollama(
        "/api/embed",
        {
            "model": EMBED_MODEL,
            "input": text,
            "truncate": False,   # лучше упасть, чем молча обрезать чанк
            "options": EMBED_OPTIONS,
            "keep_alive": "24h",
        },
        timeout=300,
        base=EMBED_URL,
    )
    return data["embeddings"][0]


def to_pgvector(embedding):
    return "[" + ",".join(map(str, embedding)) + "]"


def retrieve_context(question: str, k=5):
    embedding_str = to_pgvector(get_embedding(question))

    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            # <=> — косинусное расстояние pgvector: 0 = совпадает по смыслу, 2 = противоположно
            cur.execute(
                """
                SELECT
                    title,
                    chunk_number,
                    content,
                    embedding <=> %s::vector AS distance
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding_str, embedding_str, k),
            )
            return cur.fetchall()


def build_prompt(question: str, context_rows):
    blocks = []

    for title, chunk_number, content, distance in context_rows:
        blocks.append(
            f"[Источник: {title}, chunk={chunk_number}]\n"
            f"{content}"
        )

    context = "\n\n".join(blocks)

    system = (
        "Ты RAG-ассистент. "
        "Отвечай на русском языке только на основании предоставленного контекста. "
        "Если ответа в контексте нет, ответь ровно одной фразой: "
        f"'{REFUSAL_TEXT}' "
        "Не придумывай факты и не используй собственные знания."
    )

    user = f"""Контекст:
{context}

Вопрос:
{question}
"""
    return system, user


def ask_ollama(system: str, user: str):
    estimated_tokens = (len(system) + len(user)) / CHARS_PER_TOKEN
    num_ctx = NUM_CTX_DEFAULT if estimated_tokens < NUM_CTX_DEFAULT * 0.85 else NUM_CTX_LARGE

    data = post_ollama(
        "/api/chat",
        {
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,   # qwen3.5 — reasoning-модель; без этого ответ в разы дольше
            "options": chat_options(num_ctx),
        },
        timeout=600,
    )
    return data["message"]["content"].strip(), data.get("prompt_eval_count", 0)


def chat_options(num_ctx=None):
    """Опции qwen для любых вызовов (лабы 1–4): одинаковые, чтобы Ollama не перезагружала модель."""
    return {**CHAT_OPTIONS, "num_ctx": num_ctx or NUM_CTX_DEFAULT}


def format_sources(context_rows):
    seen = []
    for title, chunk_number, _content, distance in context_rows:
        seen.append(f"{title} (chunk {chunk_number}, distance {distance:.3f})")
    return "; ".join(seen)


def rag_answer(question: str, k=5):
    started = time.perf_counter()

    context_rows = retrieve_context(question, k=k)
    retrieved = time.perf_counter()

    system, user = build_prompt(question, context_rows)
    answer, prompt_tokens = ask_ollama(system, user)

    finished = time.perf_counter()

    return {
        "question": question,
        "answer": answer,
        "context": context_rows,
        "sources": format_sources(context_rows),
        "prompt_tokens": prompt_tokens,
        "retrieval_time": retrieved - started,
        "llm_time": finished - retrieved,
        "time": finished - started,
    }


if __name__ == "__main__":
    question = input("Введите вопрос: ").strip()
    k = int(input("Top-K [5]: ").strip() or "5")

    result = rag_answer(question, k)

    print("\n=== НАЙДЕННЫЕ ЧАНКИ ===")
    for title, chunk_number, content, distance in result["context"]:
        print(
            f"\n{title}, chunk={chunk_number}, "
            f"distance={distance:.4f}"
        )
        print(content[:500])

    print("\n=== ОТВЕТ ===")
    print(result["answer"])

    print("\n=== ИСТОЧНИКИ ===")
    for title, chunk_number, _content, distance in result["context"]:
        print(f"- {title}, chunk {chunk_number} (distance {distance:.4f})")

    print(
        f"\nВремя: {result['time']:.2f} сек. "
        f"(поиск {result['retrieval_time']:.2f}, LLM {result['llm_time']:.2f}); "
        f"токенов в промпте: {result['prompt_tokens']}"
    )
