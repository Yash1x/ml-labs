"""labs-api — все лабораторные как OpenAI-совместимые «модели».

Open WebUI подключается сюда как к обычному OpenAI API (OPENAI_API_BASE_URLS)
и показывает каждую лабу как отдельную модель:

    GET  /v1/models              — список лаб
    POST /v1/chat/completions    — вопрос в лабу (stream и обычный режим)

Сейчас подключена:
    lab-rag  — RAG по документам (код из ../lab-rag/rag_answer_lab.py)
"""
import json
import os
import sys
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

sys.path.insert(0, os.getenv("LAB_RAG_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "lab-rag")))
from rag_answer_lab import rag_answer  # noqa: E402

RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))

MODELS = {
    "lab-rag": "Лаба 1 · RAG",
}

app = FastAPI(title="ml-labs API")


# ---------------------------------------------------------------- utils

def last_user_text(messages):
    """Текст последнего сообщения пользователя (content — строка или список частей)."""
    for message in reversed(messages or []):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return " ".join(
                part.get("text", "") for part in content if part.get("type") == "text"
            ).strip()
    return ""


def format_rag_answer(result):
    """Ответ + источники + найденные фрагменты (раскрывающийся блок) в Markdown."""
    lines = [result["answer"], "", "**Источники:**"]
    for i, (title, chunk, _content, distance) in enumerate(result["context"], start=1):
        lines.append(f"{i}. {title}, фрагмент {chunk} — расстояние {distance:.3f}")

    lines += ["", "<details>", f"<summary>Найденные фрагменты (Top-{len(result['context'])})</summary>", ""]
    for title, chunk, content, distance in result["context"]:
        snippet = content[:600].replace("\n", " ")
        lines += [f"**{title}, фрагмент {chunk}** (расстояние {distance:.3f})", "", f"> {snippet}…", ""]
    lines.append("</details>")

    lines += [
        "",
        f"_Время: {result['time']:.1f} с (поиск {result['retrieval_time']:.2f} с, "
        f"модель {result['llm_time']:.1f} с), токенов в промпте: {result['prompt_tokens']}_",
    ]
    return "\n".join(lines)


async def run_lab(model, messages):
    question = last_user_text(messages)
    if not question:
        return "Напиши вопрос текстом."

    if model == "lab-rag":
        try:
            result = await run_in_threadpool(rag_answer, question, RAG_TOP_K)
        except Exception as exc:  # Ollama/БД недоступны — показываем причину в чате
            return f"⚠️ Ошибка RAG: {exc}"
        return format_rag_answer(result)

    raise HTTPException(status_code=404, detail=f"Неизвестная лаба: {model}")


def completion_chunk(cid, model, delta, finish_reason=None):
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


# ---------------------------------------------------------------- routes

@app.get("/health")
def health():
    return {"ok": True, "models": list(MODELS)}


@app.get("/v1/models")
@app.get("/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {"id": mid, "object": "model", "created": 0, "owned_by": "ml-labs", "name": name}
            for mid, name in MODELS.items()
        ],
    }


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    model = body.get("model", "")
    if model not in MODELS:
        raise HTTPException(status_code=404, detail=f"Неизвестная лаба: {model}")

    text = await run_lab(model, body.get("messages", []))
    cid = f"chatcmpl-{uuid.uuid4().hex}"

    if body.get("stream"):
        def events():
            for delta, finish in (
                ({"role": "assistant"}, None),
                ({"content": text}, None),
                ({}, "stop"),
            ):
                yield f"data: {json.dumps(completion_chunk(cid, model, delta, finish), ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return {
        "id": cid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
